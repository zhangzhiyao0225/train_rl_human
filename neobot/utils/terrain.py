from . import terrain_utils
import numpy as np
from scipy.ndimage import binary_dilation


class TerrainGenerator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.mesh_type = self.cfg.terrain.mesh_type
        if self.mesh_type == "plane":
            return
        # ---- Safe parkour fallback ----
        if not hasattr(self.cfg.terrain, "parkour"):
            class DummyParkour:
                enable = False
                num_goals = 0
                y_range = [-0.4, 0.4]
                add_roughness = False
                roughness_height = [0.02, 0.06]
                downsampled_scale = 0.1
                min_stair_height = 0.05
                max_stair_height = 0.15
                min_gap_size = 0.3
                max_gap_size = 0.8
                origin_zero_z = False
                edge_width_thresh = 0.2
            self.cfg.terrain.parkour = DummyParkour()

        # row represents level, col represents terrain type
        self.num_rows = self.cfg.terrain.num_rows
        self.num_cols = self.cfg.terrain.num_cols
        self.num_sub_terrains = self.num_rows * self.num_cols

        self.terrain_proportions = np.array(
            [
                np.sum(self.cfg.terrain.terrain_proportions[: i + 1])
                for i in range(len(self.cfg.terrain.terrain_proportions))
            ]
        )
        self.terrain_proportions /= np.sum(self.cfg.terrain.terrain_proportions)

        # Terrain size
        self.env_length_m = self.cfg.terrain.terrain_length
        self.env_width_m = self.cfg.terrain.terrain_width
        self.env_length_px = int(self.env_length_m / self.cfg.terrain.horizontal_scale)
        self.env_width_px = int(self.env_width_m / self.cfg.terrain.horizontal_scale)
        self.border_px = int(
            self.cfg.terrain.border_size / self.cfg.terrain.horizontal_scale
        )
        self.tot_cols = int(self.num_cols * self.env_width_px + 2 * self.border_px)
        self.tot_rows = int(self.num_rows * self.env_length_px + 2 * self.border_px)

        # Variables used in training
        self.height_field_raw = np.zeros(
            (self.tot_rows, self.tot_cols), dtype=np.int16
        )  # This is the height samples map
        self.height_field_measurement = np.zeros(
            (3, self.tot_rows, self.tot_cols), dtype=np.int16
        )  # This is the height samples map
        self.height_field_noised = np.zeros(
            (self.tot_rows, self.tot_cols), dtype=np.int16
        )
        self.base_height_target_field = np.zeros(
            (self.tot_rows, self.tot_cols), dtype=np.int16
        )
        self.parkour_goals = np.zeros(
            (
                cfg.terrain.num_rows,
                cfg.terrain.num_cols,
                cfg.terrain.parkour.num_goals,
                3,
            )
        )
        self.parkour_x_edge_mask = np.zeros(
            (self.num_rows, self.num_cols, self.num_cols), dtype=np.float32
        )

        # self.height_field_fractal_raw = np.array([0])
        # if self.cfg.terrain.fractal_all:
        #     terrain = terrain_utils.SubTerrain(
        #         "terrain",
        #         width=self.tot_cols,
        #         length=self.tot_rows,
        #         horizontal_scale=self.cfg.terrain.horizontal_scale,
        #         vertical_scale=self.cfg.terrain.vertical_scale,
        #     )
        #     terrain_utils.fractal_terrain(
        #         terrain,
        #         frequency=self.cfg.terrain.fractal_all_param.frequency,
        #         fractal_octaves=self.cfg.terrain.fractal_all_param.fractal_octaves,
        #         fractal_lacunarity=self.cfg.terrain.fractal_all_param.fractal_lacunarity,
        #         fractal_gain=self.cfg.terrain.fractal_all_param.fractal_gain,
        #         z_scale=self.cfg.terrain.fractal_all_param.z_scale,
        #     )

        # self.height_field_raw += terrain.height_field_raw
        # self.height_field_fractal_raw = self.height_field_raw.copy()

        # self.gait_allowed_field = np.ones(
        #     (self.tot_rows, self.tot_cols), dtype=np.float32
        # )
        self.terrain_type = np.zeros((self.num_rows, self.num_cols))
        self.idx = 0

        self.env_origins = np.zeros((self.num_rows, self.num_cols, 3))

        self.platform_size = self.cfg.terrain.platform_size

        self.max_difficulty = (self.num_rows - 1) / self.num_rows
        if self.max_difficulty == 0.0:
            self.max_difficulty = 1.0

        if self.cfg.curriculum.enable_terrain_curriculum:
            self.curriculum_terrain()
        else:
            self.random_terrain()

        self.height_field_noised = self.height_field_raw.copy()
        if hasattr(self.cfg.terrain, "scan_noise"):
            rand_flat_number = (
                self.cfg.terrain.scan_noise.square_number
                * (self.num_rows + 1)
                * (self.num_cols + 1)
            )
            square_noise_size_min_px = int(
                self.cfg.terrain.scan_noise.square_size_min
                / self.cfg.terrain.horizontal_scale
            )
            square_noise_size_max_px = int(
                self.cfg.terrain.scan_noise.square_size_max
                / self.cfg.terrain.horizontal_scale
            )
            square_height_max_px = int(
                self.cfg.terrain.scan_noise.square_height_max
                / self.cfg.terrain.vertical_scale
            )
            for _ in range(rand_flat_number):
                x = np.random.randint(
                    0 + self.border_px, self.tot_rows - self.border_px
                )
                y = np.random.randint(
                    0 + self.border_px, self.tot_cols - self.border_px
                )
                size = np.random.randint(
                    square_noise_size_min_px, square_noise_size_max_px
                )
                x0 = np.clip(x - size, 0, self.tot_rows - 1)
                y0 = np.clip(y - size, 0, self.tot_cols - 1)
                x1 = np.clip(x + size, 0, self.tot_rows - 1)
                y1 = np.clip(y + size, 0, self.tot_cols - 1)
                self.height_field_noised[x0:x1, y0:y1] += np.random.randint(
                    -square_height_max_px, square_height_max_px
                )

        if self.mesh_type == "trimesh":
            self.vertices, self.triangles, self.parkour_x_edge_mask = (
                terrain_utils.convert_heightfield_to_trimesh(
                    self.height_field_raw,
                    # self.height_field_noised,
                    self.cfg.terrain.horizontal_scale,
                    self.cfg.terrain.vertical_scale,
                    self.cfg.terrain.slope_threshold,
                )
            )
            half_edge_width = int(
                self.cfg.terrain.parkour.edge_width_thresh
                / self.cfg.terrain.horizontal_scale
            )
            struecure = np.ones((half_edge_width * 2 + 1, 1))
            self.parkour_x_edge_mask = binary_dilation(
                self.parkour_x_edge_mask, structure=struecure
            )
            print(
                "Created {} vertices and {} triangles".format(
                    len(self.vertices), len(self.triangles)
                )
            )

    def curriculum_terrain(self):
        for j in range(self.num_cols):
            for i in range(self.num_rows):
                if self.num_rows == 1:
                    difficulty = 1.0
                else:
                    difficulty = i / (self.num_rows - 1)
                choice = j / self.num_cols + 0.001
                terrain = self.make_terrain(choice, difficulty)
                self.add_terrain_to_map(terrain, i, j)

    def random_terrain(self):
        # Create all random sub-terrains
        for k in range(self.num_sub_terrains):
            (i, j) = np.unravel_index(k, (self.num_rows, self.num_cols))
            choice = np.random.uniform(0, 1)
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            terrain = self.make_terrain(choice, difficulty)
            self.add_terrain_to_map(terrain, i, j)

    def make_terrain(self, choice, difficulty) -> terrain_utils.SubTerrain:
        terrain = terrain_utils.SubTerrain(
            "terrain",
            width=self.env_width_px,
            length=self.env_length_px,
            horizontal_scale=self.cfg.terrain.horizontal_scale,
            vertical_scale=self.cfg.terrain.vertical_scale,
        )

        rough_flat_min_height = (
            -self.cfg.terrain.rough_flat_range[0]
            - difficulty
            * (
                self.cfg.terrain.rough_flat_range[1]
                - self.cfg.terrain.rough_flat_range[0]
            )
            / self.max_difficulty
        )
        rough_flat_max_height = (
            self.cfg.terrain.rough_flat_range[0]
            + difficulty
            * (
                self.cfg.terrain.rough_flat_range[1]
                - self.cfg.terrain.rough_flat_range[0]
            )
            / self.max_difficulty
        )
        slope = (
            self.cfg.terrain.slope_range[0]
            + difficulty
            * (self.cfg.terrain.slope_range[1] - self.cfg.terrain.slope_range[0])
            / self.max_difficulty
        )
        rough_slope_min_height = (
            -self.cfg.terrain.rough_slope_range[0]
            - difficulty
            * (
                self.cfg.terrain.rough_slope_range[1]
                - self.cfg.terrain.rough_slope_range[0]
            )
            / self.max_difficulty
        )
        rough_slope_max_height = (
            self.cfg.terrain.rough_slope_range[0]
            + difficulty
            * (
                self.cfg.terrain.rough_slope_range[1]
                - self.cfg.terrain.rough_slope_range[0]
            )
            / self.max_difficulty
        )
        stair_width = self.cfg.terrain.stair_width_range[0] + difficulty * (
            self.cfg.terrain.stair_width_range[1]
            - self.cfg.terrain.stair_width_range[0]
        ) / self.max_difficulty * np.random.normal(1.0, 0.1)
        stair_height = self.cfg.terrain.stair_height_range[0] + difficulty * (
            self.cfg.terrain.stair_height_range[1]
            - self.cfg.terrain.stair_height_range[0]
        ) / self.max_difficulty * np.random.normal(1.0, 0.1)
        discrete_obstacles_height = (
            self.cfg.terrain.discrete_height_range[0]
            + difficulty
            * (
                self.cfg.terrain.discrete_height_range[1]
                - self.cfg.terrain.discrete_height_range[0]
            )
            / self.max_difficulty
        )
        gap_size = 1.0 * difficulty
        pit_size = 1.0 * difficulty
        amplitude = 0.1 + 0.1 * difficulty

        idx = 0
        if choice < self.terrain_proportions[0]:
            # Flat terrain
            idx = 1
        elif choice < self.terrain_proportions[1]:
            # Rough flat
            idx = 2
            terrain_utils.random_uniform_terrain(
                terrain,
                min_height=rough_flat_min_height,
                max_height=rough_flat_max_height,
                step=0.005,
                downsampled_scale=0.2,
            )
        elif choice < self.terrain_proportions[2]:
            # Up-slope terrain
            idx = 3
            terrain_utils.pyramid_sloped_terrain(
                terrain, slope=slope, platform_size=self.platform_size
            )
        elif choice < self.terrain_proportions[3]:
            # Down-slope terrain
            idx = 4
            slope *= -1
            terrain_utils.pyramid_sloped_terrain(
                terrain, slope=slope, platform_size=self.platform_size
            )
        elif choice < self.terrain_proportions[4]:
            # Rough up-slope terrain
            idx = 5
            terrain_utils.pyramid_sloped_terrain(
                terrain, slope=slope, platform_size=self.platform_size
            )
            terrain_utils.random_uniform_terrain(
                terrain,
                min_height=rough_slope_min_height,
                max_height=rough_slope_max_height,
                step=0.005,
                downsampled_scale=0.2,
            )
        elif choice < self.terrain_proportions[5]:
            # Rough down-slope terrain
            slope *= -1
            idx = 6
            terrain_utils.pyramid_sloped_terrain(
                terrain, slope=slope, platform_size=self.platform_size
            )
            terrain_utils.random_uniform_terrain(
                terrain,
                min_height=rough_slope_min_height,
                max_height=rough_slope_max_height,
                step=0.005,
                downsampled_scale=0.2,
            )
        elif choice < self.terrain_proportions[6]:
            # Up-stair terrain
            idx = 7
            terrain_utils.pyramid_stairs_terrain(
                terrain,
                step_width=stair_width,
                step_height=stair_height,
                platform_size=self.platform_size,
            )
        elif choice < self.terrain_proportions[7]:
            # Down-stair terrain
            idx = 8
            stair_height *= -1
            terrain_utils.pyramid_stairs_terrain(
                terrain,
                step_width=stair_width,
                step_height=stair_height,
                platform_size=self.platform_size,
            )
        elif choice < self.terrain_proportions[8]:
            # Discrete obstacles terrain
            idx = 9
            num_rectangles = 20
            rectangle_min_size = 1.0
            rectangle_max_size = 2.0
            terrain_utils.discrete_obstacles_terrain(
                terrain,
                max_height=discrete_obstacles_height,
                min_size=rectangle_min_size,
                max_size=rectangle_max_size,
                num_rects=num_rectangles,
                platform_size=self.platform_size,
            )
        elif choice < self.terrain_proportions[9]:
            # Wave terrain
            idx = 10
            terrain_utils.wave_terrain(
                terrain,
                num_waves=3,
                amplitude=amplitude,
            )
        elif choice < self.terrain_proportions[10]:
            # Gap terrain
            idx = 11
            terrain_utils.gap_terrain(
                terrain, gap_size=gap_size, platform_size=self.platform_size
            )
        elif choice < self.terrain_proportions[11]:
            # Pit terrain
            idx = 12
            terrain_utils.pit_terrain(
                terrain, depth=pit_size, platform_size=self.platform_size
            )
        elif choice < self.terrain_proportions[12]:
            # Parkour flat
            idx = 13
            terrain_utils.parkour_flat_terrain(
                terrain,
                platform_len=2.5,
                platform_height=0.0,
                num_goals=self.cfg.terrain.parkour.num_goals,
                x_range=[1.5, 2.4],
                y_range=self.cfg.terrain.parkour.y_range,
            )
            if self.cfg.terrain.parkour.add_roughness:
                terrain_utils.parkour_add_roughness(
                    terrain,
                    self.cfg.terrain.parkour.roughness_height,
                    1.0,
                    self.cfg.terrain.parkour.downsampled_scale,
                )
        elif choice < self.terrain_proportions[13]:
            # Parkour Crossing slops
            idx = 14
            x_range = [-0.1, 0.1 + 0.3 * difficulty]
            y_range = [0.2, 0.3 + 0.1 * difficulty]
            stone_len = [1.0 - 0.15 * difficulty, 1.2 - 0.10 * difficulty]
            incline_height = 0.20 * difficulty
            # total incline height = 0.4, width 1.5, slope 15 deg.
            last_incline_height = incline_height + 0.06 - 0.06 * difficulty
            terrain_utils.parkour_crossing_slope_terrain(
                terrain,
                num_goals=self.cfg.terrain.parkour.num_goals,
                x_range=x_range,
                y_range=y_range,
                incline_height=incline_height,
                stone_len=stone_len,
                stone_width=1.5,
                last_incline_height=last_incline_height,
                last_stone_len=1.6,
                pad_height=0.0,
                pit_depth=[0.2, 1.0],
            )
            if self.cfg.terrain.parkour.add_roughness:
                terrain_utils.parkour_add_roughness(
                    terrain,
                    self.cfg.terrain.parkour.roughness_height,
                    1.0,
                    self.cfg.terrain.parkour.downsampled_scale,
                )
        elif choice < self.terrain_proportions[14]:
            # Parkour Step
            idx = 15
            terrain_utils.parkour_step_terrain(
                terrain,
                num_goals=self.cfg.terrain.parkour.num_goals,
                step_height=self.cfg.terrain.parkour.min_stair_height
                + (
                    self.cfg.terrain.parkour.max_stair_height
                    - self.cfg.terrain.parkour.min_stair_height
                )
                * difficulty,
                x_range=[1.0, 1.5],
                y_range=self.cfg.terrain.parkour.y_range,
                half_valid_width=[0.8, 1.2],
                pad_height=0,
            )
            if self.cfg.terrain.parkour.add_roughness:
                terrain_utils.parkour_add_roughness(
                    terrain,
                    self.cfg.terrain.parkour.roughness_height,
                    1.0,
                    self.cfg.terrain.parkour.downsampled_scale,
                )
        elif choice < self.terrain_proportions[15]:
            # Parkour Gap
            idx = 16
            terrain_utils.parkour_gap_terrain(
                terrain,
                num_goals=self.cfg.terrain.parkour.num_goals,
                gap_size=self.cfg.terrain.parkour.min_gap_size
                + (
                    self.cfg.terrain.parkour.max_gap_size
                    - self.cfg.terrain.parkour.min_gap_size
                )
                * difficulty,
                gap_depth=[0.2, 1.2],
                pad_height=0.0,
                x_range=[0.8, 1.5],
                y_range=self.cfg.terrain.parkour.y_range,
                half_valid_width=[0.6, 1.2],
            )
            if self.cfg.terrain.parkour.add_roughness:
                terrain_utils.parkour_add_roughness(
                    terrain,
                    self.cfg.terrain.parkour.roughness_height,
                    1.0,
                    self.cfg.terrain.parkour.downsampled_scale,
                )

        # elif choice < self.terrain_proportions[12]:
        #     # Bridge
        #     idx = 13
        #     terrain_utils.bridge_terrain(terrain, width=0.5)
        # elif choice < self.terrain_proportions[13]:
        #     idx = 14
        #     terrain_utils.hurdle_terrain(terrain, width=0.05)
        # elif choice < self.terrain_proportions[14]:
        #     # Symmetric slope terrain
        #     idx = 15
        #     terrain_utils.symmetric_slope_terrain(terrain)
        # elif choice < self.terrain_proportions[15]:
        #     # Horizontal gap terrain
        #     idx = 16
        #     terrain_utils.horizontal_gap_terrain(terrain)
        # elif choice < self.terrain_proportions[16]:
        #     idx = 17
        #     terrain_utils.linear_stair_terrain(terrain)
        # elif choice < self.terrain_proportions[17]:
        #     idx = 18
        #     terrain_utils.continuous_slope_terrain(terrain)
        # elif choice < self.terrain_proportions[18]:
        #     idx = 19
        #     terrain_utils.crossing_slope_terrain(terrain)
        # elif choice < self.terrain_proportions[19]:
        #     idx = 20
        #     terrain_utils.sticks_terrain(terrain)
        # elif choice < self.terrain_proportions[20]:
        #     idx = 21
        #     terrain_utils.stones_terrain(
        #         terrain,
        #         platform_size=self.platform_size,
        #         stone_size=self.cfg.terrain.stones_param.stone_size,
        #         gap_size=self.cfg.terrain.stones_param.gap_size,
        #     )

        self.idx = idx
        return terrain

    def add_terrain_to_map(self, terrain: terrain_utils.SubTerrain, i, j):
        """
        Add terrain to the height field map.
        Compute the world coordinates of the environment origin
        """
        # Pixels coordinates, biased by the border w.r.t. world coordinates
        start_x = self.border_px + i * self.env_length_px
        end_x = self.border_px + (i + 1) * self.env_length_px
        start_y = self.border_px + j * self.env_width_px
        end_y = self.border_px + (j + 1) * self.env_width_px
        self.height_field_raw[start_x:end_x, start_y:end_y] += terrain.height_field_raw
        self.height_field_measurement[
            :, start_x:end_x, start_y:end_y
        ] += terrain.height_field_measurement
        self.base_height_target_field[
            start_x:end_x, start_y:end_y
        ] += terrain.base_height_target_field

        # World coordinates
        x1 = int((self.env_length_m / 2.0 - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length_m / 2.0 + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width_m / 2.0 - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width_m / 2.0 + 1) / terrain.horizontal_scale)
        if self.cfg.terrain.parkour.enable:
            env_origin_x = i * self.env_length_m + 1.0
            env_origin_y = (j + 0.5) * self.env_width_m
            if self.cfg.terrain.parkour.origin_zero_z:
                env_origin_z = 0.0
            else:
                env_origin_z = (
                    np.max(terrain.height_field_raw[x1:x2, y1:y2])
                    * terrain.vertical_scale
                )
        else:
            env_origin_x = (i + 0.5) * self.env_length_m
            env_origin_y = (j + 0.5) * self.env_width_m
            env_origin_z = (
                np.max(terrain.height_field_raw[x1:x2, y1:y2]) * terrain.vertical_scale
            )

        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]
        self.terrain_type[i, j] = self.idx
        self.parkour_goals[i, j, :, :2] = terrain.parkour_goals + [
            i * self.env_length_m,
            j * self.env_width_m,
        ]
