from matplotlib.pyplot import step
import numpy as np
from numpy.random import choice
from scipy import interpolate

from isaacgym import gymutil, gymapi
from math import sqrt


def convert_heightfield_to_trimesh(
    height_field_raw, horizontal_scale, vertical_scale, slope_threshold=0.7
):
    """
    Convert a heightfield array to a triangle mesh represented by vertices and triangles.
    Optionally, corrects vertical surfaces above the provide slope threshold:

        If (y2-y1)/(x2-x1) > slope_threshold -> Move A to A' (set x1 = x2). Do this for all directions.
                   B(x2,y2)
                  /|
                 / |
                /  |
        (x1,y1)A---A'(x2',y1)

    Parameters:
        height_field_raw (np.array): input heightfield
        horizontal_scale (float): horizontal scale of the heightfield [meters]
        vertical_scale (float): vertical scale of the heightfield [meters]
        slope_threshold (float): the slope threshold above which surfaces are made vertical. If None no correction is applied (default: None)
    Returns:
        vertices (np.array(float)): array of shape (num_vertices, 3). Each row represents the location of each vertex [meters]
        triangles (np.array(int)): array of shape (num_triangles, 3). Each row represents the indices of the 3 vertices connected by this triangle.
    """
    hf = height_field_raw
    num_rows = hf.shape[0]
    num_cols = hf.shape[1]

    y = np.linspace(0, (num_cols - 1) * horizontal_scale, num_cols)
    x = np.linspace(0, (num_rows - 1) * horizontal_scale, num_rows)
    yy, xx = np.meshgrid(y, x)

    slope_threshold *= horizontal_scale / vertical_scale
    move_x = np.zeros((num_rows, num_cols))
    move_y = np.zeros((num_rows, num_cols))
    move_corners = np.zeros((num_rows, num_cols))
    move_x[: num_rows - 1, :] += (
        hf[1:num_rows, :] - hf[: num_rows - 1, :] > slope_threshold
    )
    move_x[1:num_rows, :] -= hf[: num_rows - 1, :] - hf[1:num_rows, :] > slope_threshold
    move_y[:, : num_cols - 1] += (
        hf[:, 1:num_cols] - hf[:, : num_cols - 1] > slope_threshold
    )
    move_y[:, 1:num_cols] -= hf[:, : num_cols - 1] - hf[:, 1:num_cols] > slope_threshold
    move_corners[: num_rows - 1, : num_cols - 1] += (
        hf[1:num_rows, 1:num_cols] - hf[: num_rows - 1, : num_cols - 1]
        > slope_threshold
    )
    move_corners[1:num_rows, 1:num_cols] -= (
        hf[: num_rows - 1, : num_cols - 1] - hf[1:num_rows, 1:num_cols]
        > slope_threshold
    )
    xx += (move_x + move_corners * (move_x == 0)) * horizontal_scale
    yy += (move_y + move_corners * (move_y == 0)) * horizontal_scale

    # create triangle mesh vertices and triangles from the heightfield grid
    vertices = np.zeros((num_rows * num_cols, 3), dtype=np.float32)
    vertices[:, 0] = xx.flatten()
    vertices[:, 1] = yy.flatten()
    vertices[:, 2] = hf.flatten() * vertical_scale
    triangles = -np.ones((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = np.arange(0, num_cols - 1) + i * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * i * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        triangles[start:stop:2, 0] = ind0
        triangles[start:stop:2, 1] = ind3
        triangles[start:stop:2, 2] = ind1
        triangles[start + 1 : stop : 2, 0] = ind0
        triangles[start + 1 : stop : 2, 1] = ind2
        triangles[start + 1 : stop : 2, 2] = ind3

    return vertices, triangles, move_x != 0


class SubTerrain:
    def __init__(
        self,
        terrain_name="terrain",
        width=256,
        length=256,
        vertical_scale=1.0,
        horizontal_scale=1.0,
        # padding_size=0.15,
    ):
        """
        Parameters:
            terrain_name (str): name of the terrain
            width (int): width of the terrain in number of points
            length (int): length of the terrain in number of points
            vertical_scale (float): vertical scale of the terrain [meters]
            horizontal_scale (float): horizontal scale of the terrain [meters]
            padding_size (float): size of the padding around the terrain for gait planning [meters]
        """
        self.terrain_name = terrain_name
        self.vertical_scale = vertical_scale
        self.horizontal_scale = horizontal_scale
        self.width = width
        self.length = length
        self.height_field_raw = np.zeros((self.length, self.width), dtype=np.int16)
        # TODO: Buffer for get height measurements with different occlusion ratios
        self.height_field_measurement = np.zeros(
            (3, self.length, self.width), dtype=np.int16
        )
        # Parkour
        self.parkour_goals = np.zeros(
            [], dtype=np.float32
        )  # In meters w.r.t. subterrain origin
        self.base_height_target_field = np.zeros(
            (self.length, self.width), dtype=np.int16
        )


def random_uniform_terrain(
    terrain: SubTerrain,
    min_height,
    max_height,
    step=1.0,
    downsampled_scale=None,
):
    """
    Generate a uniform noise terrain

    Parameters
        terrain (SubTerrain): the terrain
        min_height (float): the minimum height of the terrain [meters]
        max_height (float): the maximum height of the terrain [meters]
        step (float): minimum height change between two points [meters]
        downsampled_scale (float): distance between two randomly sampled points ( musty be larger or equal to terrain.horizontal_scale)

    """
    if downsampled_scale is None:
        downsampled_scale = terrain.horizontal_scale

    # switch parameters to discrete units
    min_height = int(min_height / terrain.vertical_scale)
    max_height = int(max_height / terrain.vertical_scale)
    step = int(step / terrain.vertical_scale)

    heights_range = np.arange(min_height, max_height + step, step)
    height_field_downsampled = np.random.choice(
        heights_range,
        (
            int(terrain.length * terrain.horizontal_scale / downsampled_scale),
            int(terrain.width * terrain.horizontal_scale / downsampled_scale),
        ),
    )

    x = np.linspace(
        0, terrain.length * terrain.horizontal_scale, height_field_downsampled.shape[0]
    )
    y = np.linspace(
        0, terrain.width * terrain.horizontal_scale, height_field_downsampled.shape[1]
    )

    f = interpolate.interp2d(y, x, height_field_downsampled, kind="linear")

    x_upsampled = np.linspace(
        0, terrain.length * terrain.horizontal_scale, terrain.length
    )
    y_upsampled = np.linspace(
        0, terrain.width * terrain.horizontal_scale, terrain.width
    )
    z_upsampled = np.rint(f(y_upsampled, x_upsampled))

    terrain.height_field_raw += z_upsampled.astype(np.int16)
    return terrain


def sloped_terrain(terrain: SubTerrain, slope=1):
    """
    Generate a sloped terrain

    Parameters:
        terrain (SubTerrain): the terrain
        slope (int): positive or negative slope
    Returns:
        terrain (SubTerrain): update terrain
    """
    x = np.arange(0, terrain.length)
    y = np.arange(0, terrain.width)
    xx, yy = np.meshgrid(x, y, sparse=True)
    xx = xx.reshape(terrain.width, 1)
    max_height = int(
        slope * (terrain.horizontal_scale / terrain.vertical_scale) * terrain.width
    )
    terrain.height_field_raw[:, np.arange(terrain.width)] += (
        max_height * xx / terrain.length
    ).astype(terrain.height_field_raw.dtype)
    return terrain


def pyramid_sloped_terrain(terrain: SubTerrain, slope=1, platform_size=1.0):
    """
    Generate a sloped terrain

    Parameters:
        terrain (terrain): the terrain
        slope (int): positive or negative slope
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    x = np.arange(0, terrain.length)
    y = np.arange(0, terrain.width)
    center_x = int(terrain.length / 2)
    center_y = int(terrain.width / 2)
    xx, yy = np.meshgrid(x, y, sparse=True)
    xx = (center_x - np.abs(center_x - xx)) / center_x
    yy = (center_y - np.abs(center_y - yy)) / center_y
    xx = xx.reshape(terrain.length, 1)
    yy = yy.reshape(1, terrain.width)
    max_height = int(
        slope
        * (terrain.horizontal_scale / terrain.vertical_scale)
        * (terrain.length / 2)
    )
    terrain.height_field_raw += (max_height * xx * yy).astype(
        terrain.height_field_raw.dtype
    )

    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size

    min_h = min(terrain.height_field_raw[x1, y1], 0)
    max_h = max(terrain.height_field_raw[x1, y1], 0)
    terrain.height_field_raw = np.clip(terrain.height_field_raw, min_h, max_h)
    return terrain


def discrete_obstacles_terrain(
    terrain: SubTerrain, max_height, min_size, max_size, num_rects, platform_size=1.0
):
    """
    Generate a terrain with gaps

    Parameters:
        terrain (terrain): the terrain
        max_height (float): maximum height of the obstacles (range=[-max, -max/2, max/2, max]) [meters]
        min_size (float): minimum size of a rectangle obstacle [meters]
        max_size (float): maximum size of a rectangle obstacle [meters]
        num_rects (int): number of randomly generated obstacles
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    max_height = int(max_height / terrain.vertical_scale)
    min_size = int(min_size / terrain.horizontal_scale)
    max_size = int(max_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    (i, j) = terrain.height_field_raw.shape
    height_range = [-max_height, -max_height // 2, max_height // 2, max_height]
    width_range = range(min_size, max_size, 4)
    length_range = range(min_size, max_size, 4)

    for _ in range(num_rects):
        width = np.random.choice(width_range)
        length = np.random.choice(length_range)
        start_i = np.random.choice(range(0, i - length, 4))
        start_j = np.random.choice(range(0, j - width, 4))
        terrain.height_field_raw[
            start_i : start_i + length, start_j : start_j + width
        ] = np.random.choice(height_range)

    x1 = (terrain.length - platform_size) // 2
    x2 = (terrain.length + platform_size) // 2
    y1 = (terrain.width - platform_size) // 2
    y2 = (terrain.width + platform_size) // 2
    terrain.height_field_raw[x1:x2, y1:y2] = 0
    return terrain


def wave_terrain(terrain: SubTerrain, num_waves=1, amplitude=1.0):
    """
    Generate a wavy terrain

    Parameters:
        terrain (terrain): the terrain
        num_waves (int): number of sine waves across the terrain.width
    Returns:
        terrain (SubTerrain): update terrain
    """
    amplitude = int(0.5 * amplitude / terrain.vertical_scale)
    if num_waves > 0:
        div = terrain.width / (num_waves * np.pi * 2)
        x = np.arange(0, terrain.length)
        y = np.arange(0, terrain.width)
        xx, yy = np.meshgrid(x, y, sparse=True)
        xx = xx.reshape(terrain.length, 1)
        yy = yy.reshape(1, terrain.width)
        terrain.height_field_raw += (
            amplitude * np.cos(yy / div) + amplitude * np.sin(xx / div)
        ).astype(terrain.height_field_raw.dtype)
    return terrain


def stairs_terrain(terrain: SubTerrain, step_width, step_height):
    """
    Generate a stairs

    Parameters:
        terrain (terrain): the terrain
        step_width (float):  the width of the step [meters]
        step_height (float):  the height of the step [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    step_width = int(step_width / terrain.horizontal_scale)
    step_height = int(step_height / terrain.vertical_scale)

    num_steps = terrain.length // step_width
    height = step_height
    for i in range(num_steps):
        terrain.height_field_raw[i * step_width : (i + 1) * step_width, :] += height
        height += step_height
    return terrain


def pyramid_stairs_terrain(
    terrain: SubTerrain, step_width, step_height, platform_size=1.0
):
    """
    Generate stairs

    Parameters:
        terrain (terrain): the terrain
        step_width (float):  the width of the step [meters]
        step_height (float): the step_height [meters]
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    step_height_m = step_height
    step_width = int(step_width / terrain.horizontal_scale)
    step_height = int(step_height / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    height = 0
    start_x = 0
    stop_x = terrain.length
    start_y = 0
    stop_y = terrain.width
    while (stop_x - start_x) > platform_size and (stop_y - start_y) > platform_size:
        start_x += step_width
        stop_x -= step_width
        start_y += step_width
        stop_y -= step_width

        # outter_start_x = start_x - terrain.padding_size
        # outter_stop_x = stop_x + terrain.padding_size
        # outter_start_y = start_y - terrain.padding_size
        # outter_stop_y = stop_y + terrain.padding_size
        # inner_start_x = start_x + terrain.padding_size
        # inner_stop_x = stop_x - terrain.padding_size
        # inner_start_y = start_y + terrain.padding_size
        # inner_stop_y = stop_y - terrain.padding_size
        # if abs(step_height_m) > 0.049:
        #     terrain.gait_allowed_field[
        #         outter_start_x:outter_stop_x, outter_start_y:outter_stop_y
        #     ] = -1.0
        #     terrain.gait_allowed_field[
        #         inner_start_x:inner_stop_x, inner_start_y:inner_stop_y
        #     ] = 1.0

        height += step_height
        terrain.height_field_raw[start_x:stop_x, start_y:stop_y] = height
    return terrain


def stepping_stones_terrain(
    terrain: SubTerrain,
    stone_size,
    stone_distance,
    max_height,
    platform_size=1.0,
    depth=-10,
):
    """
    Generate a stepping stones terrain

    Parameters:
        terrain (terrain): the terrain
        stone_size (float): horizontal size of the stepping stones [meters]
        stone_distance (float): distance between stones (i.e size of the holes) [meters]
        max_height (float): maximum height of the stones (positive and negative) [meters]
        platform_size (float): size of the flat platform at the center of the terrain [meters]
        depth (float): depth of the holes (default=-10.) [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    stone_size = int(stone_size / terrain.horizontal_scale)
    stone_distance = int(stone_distance / terrain.horizontal_scale)
    max_height = int(max_height / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)
    height_range = np.arange(-max_height - 1, max_height, step=1)

    start_x = 0
    start_y = 0
    terrain.height_field_raw[:, :] = int(depth / terrain.vertical_scale)
    if terrain.width >= terrain.length:
        while start_y < terrain.width:
            stop_y = min(terrain.width, start_y + stone_size)
            start_x = np.random.randint(0, stone_size)
            # fill first hole
            stop_x = max(0, start_x - stone_distance)
            terrain.height_field_raw[0:stop_x, start_y:stop_y] = np.random.choice(
                height_range
            )
            # fill row
            while start_x < terrain.length:
                stop_x = min(terrain.length, start_x + stone_size)
                terrain.height_field_raw[start_x:stop_x, start_y:stop_y] = (
                    np.random.choice(height_range)
                )
                start_x += stone_size + stone_distance
            start_y += stone_size + stone_distance
    elif terrain.length > terrain.width:
        while start_x < terrain.length:
            stop_x = min(terrain.length, start_x + stone_size)
            start_y = np.random.randint(0, stone_size)
            # fill first hole
            stop_y = max(0, start_y - stone_distance)
            terrain.height_field_raw[start_x:stop_x, 0:stop_y] = np.random.choice(
                height_range
            )
            # fill column
            while start_y < terrain.width:
                stop_y = min(terrain.width, start_y + stone_size)
                terrain.height_field_raw[start_x:stop_x, start_y:stop_y] = (
                    np.random.choice(height_range)
                )
                start_y += stone_size + stone_distance
            start_x += stone_size + stone_distance

    x1 = (terrain.length - platform_size) // 2
    x2 = (terrain.length + platform_size) // 2
    y1 = (terrain.width - platform_size) // 2
    y2 = (terrain.width + platform_size) // 2
    terrain.height_field_raw[x1:x2, y1:y2] = 0
    return terrain


def gap_terrain(terrain: SubTerrain, gap_size, platform_size=1.0):
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size

    # The order of coordinates in the subterrain is: y, x
    terrain.height_field_raw[
        center_x - x2 : center_x + x2, center_y - y2 : center_y + y2
    ] = -1000
    terrain.height_field_raw[
        center_x - x1 : center_x + x1, center_y - y1 : center_y + y1
    ] = 0


def pit_terrain(terrain: SubTerrain, depth, platform_size=1.0):
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    terrain.height_field_raw[x1:x2, y1:y2] = -depth


def bridge_terrain(terrain: SubTerrain, length=3.0, width=1.0, depth=-1000):
    width = int(width / terrain.horizontal_scale)
    length = int(length / terrain.horizontal_scale)
    x1 = terrain.length // 2 - length // 2
    x2 = terrain.length // 2 + length // 2
    y1 = 0
    y2 = terrain.width // 2 - width // 2
    y3 = terrain.width // 2 + width // 2
    y4 = terrain.width
    terrain.height_field_raw[x1:x2, y1:y2] = depth
    terrain.height_field_raw[x1:x2, y3:y4] = depth


def hurdle_terrain(terrain: SubTerrain, height=0.3, length=2.0, width=0.10):
    # BUG: Current resolution is 0.1
    height = int(height / terrain.vertical_scale)
    length = int(length / terrain.horizontal_scale)
    width = int(width / terrain.horizontal_scale)
    x1 = terrain.length // 2
    x2 = x1 + (width if width > 1 else 2)
    y1 = terrain.width // 2 - length // 2
    y2 = terrain.width // 2 + length // 2
    terrain.height_field_raw[x1:x2, y1:y2] = height


def symmetric_slope_terrain(terrain: SubTerrain, slope=0.4663076581549986):
    """
    Parameters:
        slope: tangent of the slope angle
    """
    l1 = int(3.0 / terrain.horizontal_scale)
    w1 = int(1.15 / terrain.horizontal_scale)
    w2 = int(0.1 / terrain.horizontal_scale)
    x1 = terrain.length // 2 - l1 // 2
    x2 = terrain.length // 2 + l1 // 2
    y2 = terrain.width // 2
    y1 = y2 - w1
    y3 = y2 + w2
    y4 = y2 + w2 + w1

    # Right
    max_height = int(slope * (terrain.horizontal_scale / terrain.vertical_scale) * w1)
    ry = np.arange(w1, -1, -1)
    terrain.height_field_raw[x1:x2, y1 : y2 + 1] += (
        max_height * ry.reshape(1, w1 + 1) / w1
    ).astype(terrain.height_field_raw.dtype)

    # Left
    ly = np.arange(0, w1 + 1)
    terrain.height_field_raw[x1:x2, y3 : y4 + 1] += (
        max_height * ly.reshape(1, w1 + 1) / w1
    ).astype(terrain.height_field_raw.dtype)


def horizontal_gap_terrain(terrain: SubTerrain, length=1.5, width=2.4, gap_size=0.5):
    length = int(length / terrain.horizontal_scale)
    width = int(width / terrain.horizontal_scale)
    gap_size = int(gap_size / terrain.horizontal_scale)
    height = int(0.15 / terrain.vertical_scale)

    x1 = terrain.length // 2 - length
    x2 = x1 + length
    x3 = x2 + gap_size
    x4 = x2 + length + gap_size
    y1 = terrain.width // 2 - width // 2
    y2 = terrain.width // 2 + width // 2

    terrain.height_field_raw[x1:x2, y1:y2] = height
    terrain.height_field_raw[x2:x3, y1:y2] = -1000
    terrain.height_field_raw[x3:x4, y1:y2] = height


def linear_stair_terrain(
    terrain: SubTerrain,
    step_height=0.15,
    step_width=0.3,
    platform_length_half=0.8,
):
    step_height = int(step_height / terrain.vertical_scale)
    step_width = int(step_width / terrain.horizontal_scale)
    platform_length_half = int(platform_length_half / terrain.horizontal_scale)
    width = int(2.4 / terrain.horizontal_scale)

    x11 = terrain.length // 2 - platform_length_half - step_width * 4
    x12 = terrain.length // 2 + platform_length_half + step_width * 4
    x21 = terrain.length // 2 - platform_length_half - step_width * 3
    x22 = terrain.length // 2 + platform_length_half + step_width * 3
    x31 = terrain.length // 2 - platform_length_half - step_width * 2
    x32 = terrain.length // 2 + platform_length_half + step_width * 2
    x41 = terrain.length // 2 - platform_length_half - step_width
    x42 = terrain.length // 2 + platform_length_half + step_width
    y1 = terrain.width // 2 - width // 2
    y2 = terrain.width // 2 + width // 2
    terrain.height_field_raw[x11 : x12 + 1, y1 : y2 + 1] = step_height * 1
    terrain.height_field_raw[x21 : x22 + 1, y1 : y2 + 1] = step_height * 2
    terrain.height_field_raw[x31 : x32 + 1, y1 : y2 + 1] = step_height * 3
    terrain.height_field_raw[x41 : x42 + 1, y1 : y2 + 1] = step_height * 4


def screw_stair_terrain(terrain: SubTerrain):
    pass


def continuous_slope_terrain(
    terrain: SubTerrain,
    slope=0.2679491924311227,
    slope_length=1.45,
    platform_size=0.8,
    width=2.4,
):
    slope_length = int(slope_length / terrain.horizontal_scale)
    width = int(width / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    x1 = terrain.length // 2 - slope_length * 2 - platform_size
    x2 = x1 + slope_length
    x3 = x2 + platform_size
    x4 = x3 + slope_length
    x5 = x4 + slope_length
    x6 = x5 + platform_size
    x7 = x6 + slope_length
    y1 = terrain.width // 2 - width // 2
    y2 = terrain.width // 2 + width // 2

    max_height = int(
        slope * (terrain.horizontal_scale / terrain.vertical_scale) * slope_length
    )
    up_x = np.arange(0, slope_length + 1)
    down_x = np.arange(slope_length, -1, -1)

    terrain.height_field_raw[x1 : x2 + 1, y1 : y2 + 1] += (
        max_height * up_x.reshape(slope_length + 1, 1) / slope_length
    ).astype(terrain.height_field_raw.dtype)
    terrain.height_field_raw[x2:x3, y1 : y2 + 1] = max_height
    terrain.height_field_raw[x3 : x4 + 1, y1 : y2 + 1] += (
        max_height * down_x.reshape(slope_length + 1, 1) / slope_length
    ).astype(terrain.height_field_raw.dtype)
    terrain.height_field_raw[x4 : x5 + 1, y1 : y2 + 1] += (
        max_height * up_x.reshape(slope_length + 1, 1) / slope_length
    ).astype(terrain.height_field_raw.dtype)
    terrain.height_field_raw[x5:x6, y1 : y2 + 1] = max_height
    terrain.height_field_raw[x6 : x7 + 1, y1 : y2 + 1] += (
        max_height * down_x.reshape(slope_length + 1, 1) / slope_length
    ).astype(terrain.height_field_raw.dtype)


def crossing_slope_terrain(
    terrain: SubTerrain, slope=0.2679491924311227, width=2.4, length=1.5
):
    width = int(width / terrain.horizontal_scale)
    length = int(length / terrain.horizontal_scale)

    x1 = terrain.length // 2 - length * 2
    x2 = x1 + length
    x3 = x2 + length
    x4 = x3 + length
    x5 = x4 + length
    y1 = terrain.width // 2 - width // 2
    y2 = terrain.width // 2 + width // 2

    max_height = int(
        slope * (terrain.horizontal_scale / terrain.vertical_scale) * width
    )
    up_y = np.arange(0, width + 1)
    down_y = np.arange(width, -1, -1)

    terrain.height_field_raw[x1:x2, y1 - 1 : y2 + 1] += (
        max_height * up_y.reshape(1, width + 1) / width
    ).astype(terrain.height_field_raw.dtype)
    terrain.height_field_raw[x2:x3, y1 - 1 : y2 + 1] += (
        max_height * down_y.reshape(1, width + 1) / width
    ).astype(terrain.height_field_raw.dtype)
    terrain.height_field_raw[x3:x4, y1 - 1 : y2 + 1] += (
        max_height * up_y.reshape(1, width + 1) / width
    ).astype(terrain.height_field_raw.dtype)
    terrain.height_field_raw[x4:x5, y1 - 1 : y2 + 1] += (
        max_height * down_y.reshape(1, width + 1) / width
    ).astype(terrain.height_field_raw.dtype)


def sticks_terrain(terrain: SubTerrain, height=2.0, distance=1.1, diameter=0.03):
    height = int(height / terrain.vertical_scale)
    distance = int(distance / terrain.horizontal_scale)
    diameter = (
        int(diameter / terrain.horizontal_scale)
        if diameter > terrain.horizontal_scale
        else 1
    )

    x1 = terrain.length // 2 - distance * 2
    x2 = x1 + distance
    x3 = x2 + distance
    x4 = x3 + distance
    x5 = x4 + distance
    y = terrain.width // 2 - diameter // 2

    terrain.height_field_raw[x1 : x1 + diameter + 1, y : y + diameter + 1] = height
    terrain.height_field_raw[x2 : x2 + diameter + 1, y : y + diameter + 1] = height
    terrain.height_field_raw[x3 : x3 + diameter + 1, y : y + diameter + 1] = height
    terrain.height_field_raw[x4 : x4 + diameter + 1, y : y + diameter + 1] = height
    terrain.height_field_raw[x5 : x5 + diameter + 1, y : y + diameter + 1] = height


def fractal_terrain(
    terrain: SubTerrain,
    frequency=10.0,
    fractal_octaves=2,
    fractal_lacunarity=2.0,
    fractal_gain=0.25,
    z_scale=0.08,
):
    def perlin_noise(shape, res):
        def f(t):
            return 6 * t**5 - 15 * t**4 + 10 * t**3

        delta = (res[0] / shape[0], res[1] / shape[1])
        d = (shape[0] // res[0], shape[1] // res[1])
        grid = (
            np.mgrid[0 : res[0] : delta[0], 0 : res[1] : delta[1]].transpose(1, 2, 0)
            % 1
        )
        # Gradients
        angles = 2 * np.pi * np.random.rand(res[0] + 1, res[1] + 1)
        gradients = np.dstack((np.cos(angles), np.sin(angles)))
        g00 = gradients[0:-1, 0:-1].repeat(d[0], 0).repeat(d[1], 1)
        g10 = gradients[1:, 0:-1].repeat(d[0], 0).repeat(d[1], 1)
        g01 = gradients[0:-1, 1:].repeat(d[0], 0).repeat(d[1], 1)
        g11 = gradients[1:, 1:].repeat(d[0], 0).repeat(d[1], 1)
        # Ramps
        n00 = np.sum(grid * g00, 2)
        n10 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1])) * g10, 2)
        n01 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1] - 1)) * g01, 2)
        n11 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1] - 1)) * g11, 2)
        # Interpolation
        t = f(grid)
        n0 = n00 * (1 - t[:, :, 0]) + t[:, :, 0] * n10
        n1 = n01 * (1 - t[:, :, 0]) + t[:, :, 0] * n11
        return np.sqrt(2) * ((1 - t[:, :, 1]) * n0 + t[:, :, 1] * n1) * 0.5 + 0.5

    x_size = terrain.length * terrain.horizontal_scale
    y_size = terrain.width * terrain.horizontal_scale
    x_scale = int(frequency * x_size)
    y_scale = int(frequency * y_size)
    amplitude = 1.0
    shape = (terrain.length, terrain.width)
    noise = np.zeros(shape, dtype=np.float32)
    for _ in range(fractal_octaves):
        noise += amplitude * perlin_noise(shape, (x_scale, y_scale)) * z_scale
        amplitude *= fractal_gain
        x_scale = int(fractal_lacunarity * x_scale)
        y_scale = int(fractal_lacunarity * y_scale)

    terrain.height_field_raw += (noise / terrain.vertical_scale).astype(
        terrain.height_field_raw.dtype
    )


def stones_terrain(
    terrain: SubTerrain, platform_size=1.0, stone_size=1.0, gap_size=0.1, depth=1.0
):
    platform_size = int(platform_size / terrain.horizontal_scale)
    stone_size = int(stone_size / terrain.horizontal_scale)
    gap_size = int(gap_size / terrain.horizontal_scale)
    depth = int(depth / terrain.vertical_scale)

    num_stones_x = (terrain.length - gap_size // 2) // (stone_size + gap_size)
    num_stones_y = (terrain.width - gap_size // 2) // (stone_size + gap_size)

    terrain.height_field_raw[:] -= depth
    for i in range(num_stones_x):
        for j in range(num_stones_y):
            x_bias = np.random.randint(-gap_size // 2, gap_size // 2)
            y_bias = np.random.randint(-gap_size // 2, gap_size // 2)
            x1 = gap_size + i * (stone_size + gap_size) + x_bias
            x2 = x1 + stone_size
            y1 = gap_size + j * (stone_size + gap_size) + y_bias
            y2 = y1 + stone_size
            terrain.height_field_raw[x1:x2, y1:y2] = 0

    platform_x0 = terrain.length // 2 - platform_size // 2
    platform_x1 = terrain.length // 2 + platform_size // 2
    platform_y0 = terrain.width // 2 - platform_size // 2
    platform_y1 = terrain.width // 2 + platform_size // 2
    terrain.height_field_raw[platform_x0:platform_x1, platform_y0:platform_y1] = 0
    terrain.height_field_raw[
        platform_x0 - gap_size // 2 : platform_x0, platform_y0:platform_y1
    ] = -depth
    terrain.height_field_raw[
        platform_x0:platform_x1, platform_y0 - gap_size // 2 : platform_y0
    ] = -depth
    terrain.height_field_raw[
        platform_x1 : platform_x1 + gap_size // 2, platform_y0:platform_y1
    ] = -depth
    terrain.height_field_raw[
        platform_x0:platform_x1, platform_y1 : platform_y1 + gap_size // 2
    ] = -depth


"""
Parkour Terrain Generation

Tracks with goals added.
"""


def parkour_add_roughness(
    terrain: SubTerrain, height=[0.02, 0.06], difficulty=1.0, downsampled_scale=0.1
):
    max_height = (height[1] - height[0]) * difficulty + height[0]
    height = np.random.uniform(height[0], max_height)
    random_uniform_terrain(
        terrain,
        min_height=-height,
        max_height=height,
        step=0.005,
        downsampled_scale=downsampled_scale,
    )


def parkour_flat_terrain(
    terrain: SubTerrain,
    platform_len=2.5,
    platform_height=0.0,
    num_goals=8,
    x_range=[1.5, 2.4],
    y_range=[-0.4, 0.4],
):
    """
    Generate a flat terrain with parkour goals

    Parameters:
        terrain (SubTerrain): the subterrain
        platform_len (float): length of the flat platform [meters]
        platform_height (float): height of the flat platform [meters]
        num_goals (int): number of parkour goals
        x_range (list): range of random x offsets for the goals [meters]
        y_range (list): range of random y offsets for the goals [meters]
    """
    goals = np.zeros((num_goals, 2), dtype=np.float32)
    mid_y = terrain.width // 2

    dis_x_min = round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = int(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[:platform_len, :] = platform_height
    terrain.base_height_target_field[:platform_len, :] = platform_height

    dis_x = platform_len
    goals[0] = [platform_len - 1, mid_y]

    for i in range(num_goals - 2):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        dis_x += rand_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.length:
        final_dis_x = terrain.length - 0.5 // terrain.horizontal_scale
    goals[-1] = [final_dis_x, mid_y]
    terrain.parkour_goals = goals * terrain.horizontal_scale


def parkour_crossing_slope_terrain(
    terrain: SubTerrain,
    platform_len=2.5,
    platform_height=0.0,
    num_goals=8,
    x_range=[1.8, 1.9],
    y_range=[0.0, 0.1],
    stone_len=[1.0, 1.2],
    stone_width=0.6,
    pad_width=0.6,
    pad_height=0.5,
    incline_height=0.1,
    last_incline_height=0.6,
    last_stone_len=1.6,
    pit_depth=[0.5, 1.0],
):
    """
    Generate a crossing slope terrain with parkour goals

    Parameters:
        terrain (SubTerrain): the subterrain
        platform_len (float): length of the flat platform [meters]
        platform_height (float): height of the flat platform [meters]
        num_stones (int): number of parkour goals
        x_range (list): range of random x offsets for the goals [meters]
        y_range (list): range of random y offsets for the goals [meters]
        stone_len (list): range of stone lengths [meters]
        stone_width (float): width of the stones [meters]

        pad_width (float): width of the padding around the track [meters]
        pad_height (float): height of the padding around the track [meters]

        incline_height (float): height of the incline at the start [meters]
        last_incline_height (float): height of the incline at the end [meters]
        last_stone_len (float): length of the last stone [meters]

        pit_depth (list): depth range for the pit [meters]

    """
    goals = np.zeros((num_goals, 2), dtype=np.float32)
    terrain.height_field_raw[:] = -round(
        np.random.uniform(pit_depth[0], pit_depth[1]) / terrain.vertical_scale
    )

    mid_y = terrain.width // 2

    stone_len = round(
        2
        * round(np.random.uniform(stone_len[0], stone_len[1]) / 2.0, 1)
        / terrain.horizontal_scale
    )
    dis_x_min = stone_len + round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = stone_len + round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = int(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[:platform_len, :] = platform_height
    terrain.base_height_target_field[:platform_len, :] = platform_height

    stone_width = round(stone_width / terrain.horizontal_scale)
    last_stone_len = round(last_stone_len / terrain.horizontal_scale)

    incline_height = int(incline_height / terrain.vertical_scale)
    last_incline_height = int(last_incline_height / terrain.vertical_scale)

    dis_x = platform_len - np.random.randint(dis_x_min, dis_x_max) + stone_len // 2
    goals[0] = [platform_len - stone_len // 2, mid_y]
    left_right_flag = np.random.randint(0, 2)
    dis_z = 0

    for i in range(num_goals - 2):
        dis_x += np.random.randint(dis_x_min, dis_x_max)
        pos_neg = round(2 * (left_right_flag - 0.5))
        dis_y = mid_y + np.random.randint(dis_y_min, dis_y_max) * pos_neg
        if i == num_goals - 3:
            dis_x += last_stone_len // 4
            heights = (
                np.tile(
                    np.linspace(-last_incline_height, last_incline_height, stone_width),
                    (last_stone_len, 1),
                )
                * pos_neg
            )
            terrain.height_field_raw[
                dis_x - last_stone_len // 2 : dis_x + last_stone_len // 2,
                dis_y - stone_width // 2 : dis_y + stone_width // 2,
            ] = (
                heights.astype(int) + dis_z
            )

            terrain.base_height_target_field[
                dis_x - last_stone_len // 2 : dis_x + last_stone_len // 2,
                dis_y - stone_width // 2 : dis_y + stone_width // 2,
            ] = (
                heights.astype(int) + dis_z
            )
        else:
            heights = (
                np.tile(
                    np.linspace(-incline_height, incline_height, stone_width),
                    (stone_len, 1),
                )
                * pos_neg
            )
            terrain.height_field_raw[
                dis_x - stone_len // 2 : dis_x + stone_len // 2,
                dis_y - stone_width // 2 : dis_y + stone_width // 2,
            ] = (
                heights.astype(int) + dis_z
            )
            terrain.base_height_target_field[
                dis_x - stone_len // 2 : dis_x + stone_len // 2,
                dis_y - stone_width // 2 : dis_y + stone_width // 2,
            ] = (
                heights.astype(int) + dis_z
            )

        goals[i + 1] = [dis_x, dis_y]

        left_right_flag = 1 - left_right_flag

    final_dis_x = dis_x + 2 * np.random.randint(dis_x_min, dis_x_max)
    final_platform_start = (
        dis_x + last_stone_len // 2 + round(0.05 // terrain.horizontal_scale)
    )
    terrain.height_field_raw[final_platform_start:, :] = platform_height
    terrain.base_height_target_field[final_platform_start:, :] = platform_height

    goals[-1] = [final_dis_x, mid_y]

    terrain.parkour_goals = goals * terrain.horizontal_scale

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height

    terrain.base_height_target_field[:, :pad_width] = pad_height
    terrain.base_height_target_field[:, -pad_width:] = pad_height
    terrain.base_height_target_field[:pad_width, :] = pad_height
    terrain.base_height_target_field[-pad_width:, :] = pad_height


def parkour_step_terrain(
    terrain: SubTerrain,
    platform_len=2.5,
    platform_height=0.0,
    num_goals=8,
    x_range=[1.5, 2.4],
    y_range=[-0.4, 0.4],
    step_height=0.15,
    pad_width=0.1,
    pad_height=0.5,
    half_valid_width=[0.8, 1.2],
):
    """
    Generate a step terrain with parkour goals

    Parameters:
        terrain (SubTerrain): the subterrain
        platform_len (float): length of the flat platform [meters]
        platform_height (float): height of the flat platform [meters]
        num_goals (int): number of parkour goals
        x_range (list): range of random x offsets for the goals [meters]
        y_range (list): range of random y offsets for the goals [meters]
        step_height (float): height of each step [meters]
        pad_width (float): width of the padding around the track [meters]
        pad_height (float): height of the padding around the track [meters]
        half_valid_width (list): range of valid widths for the steps [meters]
    """
    goals = np.zeros((num_goals, 2), dtype=np.float32)
    mid_y = terrain.width // 2

    dis_x_min = round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    step_height = round(step_height / terrain.vertical_scale)

    half_valid_width = round(
        np.random.uniform(half_valid_width[0], half_valid_width[1])
        / terrain.horizontal_scale
    )

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = int(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[:platform_len, :] = platform_height
    terrain.base_height_target_field[:platform_len, :] = platform_height

    dis_x = platform_len
    last_dis_x = dis_x
    stair_height = 0
    goals[0] = [platform_len - round(1 / terrain.horizontal_scale), mid_y]
    for i in range(num_goals - 2):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        if i < num_goals // 2 - 1:
            stair_height += step_height
        elif i > num_goals // 2 - 1:
            stair_height -= step_height
        terrain.height_field_raw[dis_x : dis_x + rand_x, :] = stair_height
        terrain.base_height_target_field[dis_x : dis_x + rand_x, :] = stair_height

        dis_x += rand_x
        terrain.height_field_raw[
            last_dis_x:dis_x, : mid_y + rand_y - half_valid_width
        ] = 0
        terrain.height_field_raw[
            last_dis_x:dis_x, mid_y + rand_y + half_valid_width :
        ] = 0
        terrain.base_height_target_field[
            last_dis_x:dis_x, : mid_y + rand_y - half_valid_width
        ] = 0
        terrain.base_height_target_field[
            last_dis_x:dis_x, mid_y + rand_y + half_valid_width :
        ] = 0

        last_dis_x = dis_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]

    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.length:
        final_dis_x = terrain.length - 0.5 // terrain.horizontal_scale
    goals[-1] = [final_dis_x, mid_y]

    terrain.parkour_goals = goals * terrain.horizontal_scale

    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height
    terrain.base_height_target_field[:, :pad_width] = pad_height
    terrain.base_height_target_field[:, -pad_width:] = pad_height
    terrain.base_height_target_field[:pad_width, :] = pad_height
    terrain.base_height_target_field[-pad_width:, :] = pad_height


def parkour_gap_terrain(
    terrain: SubTerrain,
    platform_len=2.5,
    platform_height=0.0,
    num_goals=8,
    gap_size=0.5,
    x_range=[1.5, 2.4],
    y_range=[-0.4, 0.4],
    half_valid_width=[0.8, 1.2],
    gap_depth=[0.2, 1.0],
    pad_width=0.1,
    pad_height=0.5,
):
    goals = np.zeros((num_goals, 2), dtype=np.float32)
    mid_y = terrain.width // 2

    jumping_height = round(gap_size / 4.0 / terrain.vertical_scale)
    gap_size = round(gap_size / terrain.horizontal_scale)
    dis_x_min = round(x_range[0] / terrain.horizontal_scale) + gap_size
    dis_x_max = round(x_range[1] / terrain.horizontal_scale) + gap_size
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = int(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[:platform_len, :] = platform_height
    terrain.base_height_target_field[:platform_len, :] = platform_height

    gap_depth = -round(
        np.random.uniform(gap_depth[0], gap_depth[1]) / terrain.vertical_scale
    )
    half_valid_width = round(
        np.random.uniform(half_valid_width[0], half_valid_width[1])
        / terrain.horizontal_scale
    )

    dis_x = platform_len
    goals[0] = [platform_len - 1, mid_y]
    last_dis_x = dis_x

    for i in range(num_goals - 2):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        dis_x += rand_x
        terrain.height_field_raw[dis_x - gap_size // 2 : dis_x + gap_size // 2, :] = (
            gap_depth
        )
        terrain.height_field_raw[
            last_dis_x:dis_x, : mid_y + rand_y - half_valid_width
        ] = gap_depth
        terrain.height_field_raw[
            last_dis_x:dis_x, mid_y + rand_y + half_valid_width :
        ] = gap_depth
        terrain.base_height_target_field[
            dis_x - gap_size // 2 : dis_x + gap_size // 2, :
        ] = jumping_height
        last_dis_x = dis_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.length:
        final_dis_x = terrain.length - 0.5 // terrain.horizontal_scale
    goals[-1] = [final_dis_x, mid_y]

    terrain.parkour_goals = goals * terrain.horizontal_scale

    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height

    terrain.base_height_target_field[:, :pad_width] = pad_height
    terrain.base_height_target_field[:, -pad_width:] = pad_height
    terrain.base_height_target_field[:pad_width, :] = pad_height
    terrain.base_height_target_field[-pad_width:, :] = pad_height
