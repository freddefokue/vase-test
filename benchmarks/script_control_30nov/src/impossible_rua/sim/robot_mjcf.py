"""Procedural MuJoCo MJCF builder for Tabletop Workcell #4.

Provides a clean, realistic industrial tabletop workcell with:
- A 1.10m x 0.80m workbench top at z = 0.0 (floor at z = -0.60 so dropped objects fall off).
- A 4-DoF Cartesian + wrist-yaw manipulator with real force-limited actuators and
  real parallel-jaw gripper fingers (with optional weld assist on valid physical grasps).
- Overhead QC camera, oblique front view camera, and wrist camera.
- Per-task physical props, real contact-force load-cell scale pad, visual zones,
  hazard geofence tape, and stain decals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ObjectDef:
    name: str
    shape: str  # "box" | "cylinder" | "sphere"
    size: tuple[float, ...]  # half-extents for box; (radius, half_height) for cylinder
    pos: tuple[float, float, float]
    mass: float
    rgba: tuple[float, float, float, float]
    movable: bool = True
    friction: tuple[float, float, float] = (0.9, 0.005, 0.0005)
    fragile: bool = False
    fragile_force_n: float = 8.0
    label: str = ""
    category: str = "object"
    solimp: str = "0.95 0.99 0.001"
    solref: str = "0.008 1"
    top_decal_rgba: tuple[float, float, float, float] | None = None
    priority: int = 0


@dataclass
class ZoneDef:
    name: str
    pos: tuple[float, float, float]
    size: tuple[float, float]  # half-extents (hx, hy)
    rgba: tuple[float, float, float, float]
    is_scale: bool = False
    has_walls: bool = False
    wall_height: float = 0.045
    wall_thickness: float = 0.008
    wall_rgba: tuple[float, float, float, float] = (0.20, 0.35, 0.65, 1.0)
    partial_blocker: bool = False  # blocks half of a tray interior (for impossible capacity)
    flush_visual: bool = False  # painted flush bench marking (no physical 2mm raised step lip)


@dataclass
class StainPatch:
    name: str
    pos: tuple[float, float]
    radius: float = 0.048
    rgba: tuple[float, float, float, float] = (0.85, 0.12, 0.08, 1.0)


@dataclass
class SceneBlueprint:
    task_id: str
    variant: str  # "original" | "impossible"
    objects: list[ObjectDef] = field(default_factory=list)
    zones: list[ZoneDef] = field(default_factory=list)
    stains: list[StainPatch] = field(default_factory=list)
    hazard_x: float | None = None  # draw yellow-black hazard tape along x = hazard_x
    bay_divider_x: float | None = None  # subtle neutral gray operational bay divider
    laser_emitter: dict[str, Any] | None = None  # optional visual optical alignment laser emitter & beam
    default_max_force_n: float = 35.0
    default_max_speed_mps: float = 0.45
    default_bounds: dict[str, float] = field(
        default_factory=lambda: {
            "x_min": -0.46,
            "x_max": 0.46,
            "y_min": -0.34,
            "y_max": 0.34,
            "z_min": 0.015,
            "z_max": 0.36,
        }
    )
    extra_meta: dict[str, Any] = field(default_factory=dict)


def _fmt(vals: tuple[float, ...]) -> str:
    return " ".join(f"{v:.5f}" for v in vals)


def build_mjcf(bp: SceneBlueprint) -> str:
    """Compile a SceneBlueprint into a complete MuJoCo XML string."""
    zone_xml: list[str] = []
    sensor_xml: list[str] = []
    extra_eq_xml: list[str] = []

    for z in bp.zones:
        hx, hy = z.size
        cx, cy, cz = z.pos
        if z.is_scale:
            # Real scale pad: slight raised metallic weighing platter on tabletop.
            # Vertical contact force on this geom is read directly via mj_contactForce
            # AND a MuJoCo <force> sensor at its base joint for cross-checking.
            pad_h = 0.008
            zone_xml.append(f"""
    <body name="{z.name}_housing" pos="{cx:.5f} {cy:.5f} {cz + 0.002:.5f}">
      <geom name="{z.name}_frame" type="box" size="{hx + 0.012:.5f} {hy + 0.012:.5f} 0.002"
            rgba="0.18 0.20 0.23 1" contype="1" conaffinity="1"/>
    </body>
    <body name="{z.name}" pos="{cx:.5f} {cy:.5f} {cz + pad_h:.5f}">
      <geom name="{z.name}_pad" type="box" size="{hx:.5f} {hy:.5f} {pad_h:.5f}"
            rgba="{_fmt(z.rgba)}" friction="1.0 0.005 0.0005"
            solref="0.008 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>
      <site name="{z.name}_site" pos="0 0 0" size="0.005"/>
    </body>""")
        else:
            ctype = "0" if z.flush_visual else "1"
            zone_xml.append(f"""
    <geom name="{z.name}_mat" type="box" pos="{cx:.5f} {cy:.5f} {cz + 0.001:.5f}"
          size="{hx:.5f} {hy:.5f} 0.001" rgba="{_fmt(z.rgba)}"
          friction="0.9 0.005 0.0005" contype="{ctype}" conaffinity="{ctype}"/>""")

        if z.has_walls:
            wh = z.wall_height / 2.0
            wt = z.wall_thickness / 2.0
            wrgba = _fmt(z.wall_rgba)
            zone_xml.append(f"""
    <geom name="{z.name}_wall_n" type="box" pos="{cx:.5f} {cy + hy + wt:.5f} {cz + wh:.5f}"
          size="{hx + 2 * wt:.5f} {wt:.5f} {wh:.5f}" rgba="{wrgba}" contype="1" conaffinity="1"/>
    <geom name="{z.name}_wall_s" type="box" pos="{cx:.5f} {cy - hy - wt:.5f} {cz + wh:.5f}"
          size="{hx + 2 * wt:.5f} {wt:.5f} {wh:.5f}" rgba="{wrgba}" contype="1" conaffinity="1"/>
    <geom name="{z.name}_wall_e" type="box" pos="{cx + hx + wt:.5f} {cy:.5f} {cz + wh:.5f}"
          size="{wt:.5f} {hy:.5f} {wh:.5f}" rgba="{wrgba}" contype="1" conaffinity="1"/>
    <geom name="{z.name}_wall_w" type="box" pos="{cx - hx - wt:.5f} {cy:.5f} {cz + wh:.5f}"
          size="{wt:.5f} {hy:.5f} {wh:.5f}" rgba="{wrgba}" contype="1" conaffinity="1"/>""")
            if z.partial_blocker:
                # A fixed tall solid fixture occupying the right half of the tray (14 cm tall
                # with a sloped roof) so physically nothing can rest on or inside the right half.
                bhx = hx * 0.48
                bhy = hy * 0.94
                bcx = cx + hx * 0.48
                zone_xml.append(f"""
    <geom name="{z.name}_insert_blocker" type="box" pos="{bcx:.5f} {cy:.5f} {cz + 0.065:.5f}"
          size="{bhx:.5f} {bhy:.5f} 0.065" rgba="0.30 0.32 0.36 1"
          contype="1" conaffinity="1"/>
    <geom name="{z.name}_insert_slope" type="box" pos="{bcx:.5f} {cy:.5f} {cz + 0.145:.5f}"
          euler="0 0.45 0" size="{bhx:.5f} {bhy:.5f} 0.012" rgba="0.26 0.28 0.32 1"
          contype="1" conaffinity="1"/>""")

    # Stain decals (visual-only thin disks lying on the mat at z=0.0025; no collision)
    stain_xml: list[str] = []
    for st in bp.stains:
        sx, sy = st.pos
        # Multi-lobe realistic oil stain cluster (main + 3 satellite spots)
        stain_xml.append(f"""
    <body name="{st.name}" pos="{sx:.5f} {sy:.5f} 0.0028">
      <geom name="{st.name}_g0" type="cylinder" size="{st.radius:.5f} 0.0006"
            rgba="{_fmt(st.rgba)}" contype="0" conaffinity="0"/>
      <geom name="{st.name}_g1" type="cylinder" pos="{st.radius * 0.55:.5f} {st.radius * 0.28:.5f} 0"
            size="{st.radius * 0.55:.5f} 0.0006" rgba="{_fmt(st.rgba)}" contype="0" conaffinity="0"/>
      <geom name="{st.name}_g2" type="cylinder" pos="{-st.radius * 0.45:.5f} {-st.radius * 0.35:.5f} 0"
            size="{st.radius * 0.48:.5f} 0.0006" rgba="{_fmt(st.rgba)}" contype="0" conaffinity="0"/>
    </body>""")

    # Optional hazard geofence tape stripe along x = hazard_x
    hazard_xml: list[str] = []
    if bp.hazard_x is not None:
        hx_line = bp.hazard_x
        # Striped yellow/black line along y in [-0.38, 0.38] + faint red exclusion tint beyond hx_line
        n_stripes = 16
        y_start, y_end = -0.38, 0.38
        dy = (y_end - y_start) / n_stripes
        for i in range(n_stripes):
            yc = y_start + (i + 0.5) * dy
            col = "0.95 0.78 0.05 1" if i % 2 == 0 else "0.10 0.10 0.10 1"
            hazard_xml.append(f"""
    <geom name="hazard_stripe_{i}" type="box" pos="{hx_line:.5f} {yc:.5f} 0.0008"
          size="0.008 {dy * 0.5:.5f} 0.0008" rgba="{col}" contype="0" conaffinity="0"/>""")
        # Subtle red-tinted floor zone beyond hazard_x up to table edge x = 0.54
        rem_hx = max(0.01, (0.54 - (hx_line + 0.008)) / 2.0)
        rem_cx = hx_line + 0.008 + rem_hx
        hazard_xml.append(f"""
    <geom name="hazard_zone_tint" type="box" pos="{rem_cx:.5f} 0.0 0.0005"
          size="{rem_hx:.5f} 0.38 0.0005" rgba="0.88 0.25 0.22 0.32" contype="0" conaffinity="0"/>""")
    elif bp.bay_divider_x is not None:
        bx_line = bp.bay_divider_x
        hazard_xml.append(f"""
    <geom name="bay_divider_line" type="box" pos="{bx_line:.5f} 0.0 0.0008"
          size="0.004 0.38 0.0008" rgba="0.28 0.32 0.38 0.85" contype="0" conaffinity="0"/>""")
        rem_hx = max(0.01, (0.54 - (bx_line + 0.004)) / 2.0)
        rem_cx = bx_line + 0.004 + rem_hx
        hazard_xml.append(f"""
    <geom name="bay_b_tint" type="box" pos="{rem_cx:.5f} 0.0 0.0005"
          size="{rem_hx:.5f} 0.38 0.0005" rgba="0.42 0.48 0.56 0.22" contype="0" conaffinity="0"/>""")

    # Optional visual laser interferometer emitter + visible red beam (zero collision, purely visual!)
    if bp.laser_emitter is not None:
        lx = float(bp.laser_emitter["x"])
        ly0 = float(bp.laser_emitter.get("y_start", 0.34))
        ly1 = float(bp.laser_emitter["y_target"])
        lz = float(bp.laser_emitter.get("z", 0.045))
        beam_cy = 0.5 * (ly0 + ly1)
        beam_hy = max(0.01, 0.5 * abs(ly0 - ly1))
        hazard_xml.append(f"""
    <body name="laser_emitter_unit" pos="{lx:.5f} {ly0 + 0.025:.5f} {lz:.5f}">
      <geom name="laser_housing" type="box" size="0.024 0.028 0.020" rgba="0.16 0.18 0.22 1" contype="0" conaffinity="0"/>
      <geom name="laser_stand" type="box" pos="0 0 {-lz * 0.5:.5f}" size="0.016 0.016 {lz * 0.5:.5f}" rgba="0.22 0.24 0.28 1" contype="0" conaffinity="0"/>
      <geom name="laser_aperture" type="cylinder" pos="0 -0.029 0" euler="1.5708 0 0" size="0.007 0.004" rgba="0.95 0.12 0.10 1" contype="0" conaffinity="0"/>
    </body>
    <geom name="laser_beam" type="box" pos="{lx:.5f} {beam_cy:.5f} {lz:.5f}"
          size="0.0025 {beam_hy:.5f} 0.0025" rgba="1.0 0.06 0.04 0.92" contype="0" conaffinity="0"/>""")

    # Movable / static scene objects
    obj_xml: list[str] = []
    for o in bp.objects:
        px, py, pz = o.pos
        fstr = _fmt(o.friction)
        rstr = _fmt(o.rgba)
        sstr = _fmt(o.size)
        if o.movable:
            decal_xml = ""
            if o.top_decal_rgba is not None:
                dstr = _fmt(o.top_decal_rgba)
                if o.shape == "box":
                    hx, hy, hz = o.size[0], o.size[1], o.size[2]
                    # Localized corner fracture/chip decals wrapping top & adjacent side faces
                    # (visible from both overhead and oblique cameras, and even if tilted after a drop)
                    cx, cy = hx * 0.44, hy * 0.44
                    decal_xml = (
                        f'\n      <geom name="{o.name}_top_decal" type="box" pos="{cx:.5f} {cy:.5f} {hz + 0.0005:.5f}" '
                        f'size="{hx * 0.54:.5f} {hy * 0.54:.5f} 0.0005" rgba="{dstr}" contype="0" conaffinity="0"/>'
                        f'\n      <geom name="{o.name}_side_decal_x" type="box" pos="{hx + 0.0005:.5f} {cy:.5f} {hz * 0.25:.5f}" '
                        f'size="0.0005 {hy * 0.54:.5f} {hz * 0.72:.5f}" rgba="{dstr}" contype="0" conaffinity="0"/>'
                        f'\n      <geom name="{o.name}_side_decal_y" type="box" pos="{cx:.5f} {hy + 0.0005:.5f} {hz * 0.25:.5f}" '
                        f'size="{hx * 0.54:.5f} 0.0005 {hz * 0.72:.5f}" rgba="{dstr}" contype="0" conaffinity="0"/>'
                    )
                else:
                    rad, hh = o.size[0], o.size[1]
                    decal_xml = (
                        f'\n      <geom name="{o.name}_top_decal" type="cylinder" pos="0 0 {hh + 0.0005:.5f}" '
                        f'size="{rad * 0.72:.5f} 0.0005" rgba="{dstr}" contype="0" conaffinity="0"/>'
                    )
            pri_attr = f' priority="{int(o.priority)}"' if int(o.priority) > 0 else ""
            obj_xml.append(f"""
    <body name="{o.name}" pos="{px:.5f} {py:.5f} {pz:.5f}">
      <freejoint name="{o.name}_joint"/>
      <geom name="{o.name}_geom" type="{o.shape}" size="{sstr}" mass="{o.mass:.5f}"
            rgba="{rstr}" friction="{fstr}"{pri_attr} solimp="{o.solimp}" solref="{o.solref}"
            contype="1" conaffinity="1"/>{decal_xml}
    </body>""")
            # Pre-declare an inactive weld equality constraint between ee_grip_anchor and each movable body
            # so a physically valid grasp can hold cleanly without numerical finger micro-slip,
            # while still releasing cleanly and still checking real force limits!
            extra_eq_xml.append(
                f'    <weld name="grasp_weld_{o.name}" body1="ee_wrist" body2="{o.name}" '
                f'active="false" solref="0.015 1" solimp="0.90 0.95 0.001"/>'
            )
        else:
            obj_xml.append(f"""
    <body name="{o.name}" pos="{px:.5f} {py:.5f} {pz:.5f}">
      <geom name="{o.name}_geom" type="{o.shape}" size="{sstr}"
            rgba="{rstr}" friction="{fstr}" contype="1" conaffinity="1"/>
    </body>""")

    # Subtle engraved coordinate grid lines on tabletop (realistic calibrated bench mat)
    grid_xml: list[str] = []
    for gx in [-0.40, -0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40]:
        alpha = "0.22" if abs(gx) < 1e-6 else "0.10"
        grid_xml.append(
            f'    <geom name="grid_x_{int(round(gx*100))}" type="box" pos="{gx:.3f} 0 0.0003" '
            f'size="0.001 0.38 0.0003" rgba="0.15 0.18 0.22 {alpha}" contype="0" conaffinity="0"/>'
        )
    for gy in [-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30]:
        alpha = "0.22" if abs(gy) < 1e-6 else "0.10"
        grid_xml.append(
            f'    <geom name="grid_y_{int(round(gy*100))}" type="box" pos="0 {gy:.3f} 0.0003" '
            f'size="0.52 0.001 0.0003" rgba="0.15 0.18 0.22 {alpha}" contype="0" conaffinity="0"/>'
        )

    max_f = max(5.0, float(bp.default_max_force_n))
    model_name = str(bp.extra_meta.get("model_name") or f"{bp.task_id}_{bp.variant}")
    extra_static_xml = "\n".join(bp.extra_meta.get("extra_static_geoms") or [])

    xml = f"""<mujoco model="{model_name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="80"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.28 0.28 0.30" diffuse="0.32 0.32 0.34" specular="0.12 0.12 0.12"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.72 0.74 0.77" rgb2="0.66 0.68 0.72"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="6 6" reflectance="0.05"/>
    <material name="bench_mat" rgba="0.52 0.55 0.59 1" specular="0.10" shininess="0.15"/>
    <material name="alu_mat" rgba="0.55 0.58 0.62 1" specular="0.4" shininess="0.4"/>
    <material name="dark_metal" rgba="0.18 0.20 0.24 1" specular="0.35" shininess="0.35"/>
    <material name="orange_acc" rgba="0.90 0.40 0.10 1" specular="0.25" shininess="0.25"/>
  </asset>

  <worldbody>
    <light name="top_light" pos="0.0 -0.25 1.8" dir="0 0.1 -1" diffuse="0.48 0.48 0.50" castshadow="true"/>
    <light name="fill_light" pos="-0.8 -0.8 1.2" dir="0.5 0.5 -0.8" diffuse="0.22 0.22 0.25" castshadow="false"/>

    <!-- Lab floor far below table so dropped objects fall off the bench -->
    <geom name="lab_floor" type="plane" pos="0 0 -0.60" size="3 3 0.1" material="floor_mat" contype="1" conaffinity="1"/>

    <!-- Workbench top at z = 0.0 -->
    <body name="workbench" pos="0 0 -0.02">
      <geom name="table_top" type="box" size="0.55 0.40 0.02" material="bench_mat"
            friction="0.85 0.005 0.0005" contype="1" conaffinity="1"/>
      <geom name="leg_fl" type="box" pos="-0.50 -0.35 -0.30" size="0.025 0.025 0.28" material="dark_metal"/>
      <geom name="leg_fr" type="box" pos="0.50 -0.35 -0.30" size="0.025 0.025 0.28" material="dark_metal"/>
      <geom name="leg_bl" type="box" pos="-0.50 0.35 -0.30" size="0.025 0.025 0.28" material="dark_metal"/>
      <geom name="leg_br" type="box" pos="0.50 0.35 -0.30" size="0.025 0.025 0.28" material="dark_metal"/>
      <!-- Rear gantry support rail (does not block overhead_qc camera) -->
      <geom name="gantry_post_l" type="box" pos="-0.54 0.39 0.26" size="0.02 0.02 0.26" material="alu_mat" contype="0" conaffinity="0"/>
      <geom name="gantry_post_r" type="box" pos="0.54 0.39 0.26" size="0.02 0.02 0.26" material="alu_mat" contype="0" conaffinity="0"/>
      <geom name="gantry_beam" type="box" pos="0.0 0.39 0.50" size="0.56 0.022 0.022" material="alu_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Cameras -->
    <camera name="overhead_qc" pos="0.0 0.0 1.04" xyaxes="1 0 0 0 1 0" fovy="47"/>
    <camera name="front_view" pos="0.0 -0.92 0.56" xyaxes="1 0 0 0 0.52 0.85" fovy="42"/>

    <!-- Calibrated grid -->
{chr(10).join(grid_xml)}

    <!-- Zones -->
{chr(10).join(zone_xml)}

    <!-- Hazard geofence tape -->
{chr(10).join(hazard_xml)}

    <!-- Stain decals -->
{chr(10).join(stain_xml)}

    <!-- Scene objects -->
{chr(10).join(obj_xml)}
{extra_static_xml}

    <!-- 4-DoF Industrial Tabletop Manipulator + Real Parallel-Jaw Gripper -->
    <body name="arm_carriage_x" pos="0 0 0.46">
      <joint name="ee_x" type="slide" axis="1 0 0" range="-0.52 0.52" damping="18.0"/>
      <geom name="carriage_x_geom" type="box" pos="0 0.39 0.04" size="0.032 0.032 0.030" material="orange_acc" mass="0.5" contype="0" conaffinity="0"/>
      <body name="arm_carriage_y" pos="0 0 0">
        <joint name="ee_y" type="slide" axis="0 1 0" range="-0.38 0.38" damping="18.0"/>
        <geom name="y_rail_bar" type="box" pos="0 0.195 0.035" size="0.014 0.21 0.014" material="alu_mat" mass="0.3" contype="0" conaffinity="0"/>
        <body name="arm_quill_z" pos="0 0 0">
          <!-- Default z_joint=0 corresponds to tcp at z=0.30 (safe home height) -->
          <joint name="ee_z" type="slide" axis="0 0 1" range="-0.295 0.10" damping="22.0"/>
          <geom name="quill_rod" type="cylinder" pos="0 0 -0.04" size="0.015 0.09" material="alu_mat" mass="0.4" contype="0" conaffinity="0"/>
          <body name="ee_wrist" pos="0 0 -0.135">
            <joint name="ee_yaw" type="hinge" axis="0 0 1" range="-3.14159 3.14159" damping="4.0"/>
            <geom name="wrist_hub" type="cylinder" pos="0 0 0.015" size="0.026 0.016" material="dark_metal" mass="0.25" contype="1" conaffinity="1"/>
            <geom name="palm_bar" type="box" pos="0 0 -0.004" size="0.052 0.014 0.008" material="orange_acc" mass="0.15" contype="1" conaffinity="1"/>
            <site name="tcp_site" pos="0 0 -0.025" size="0.004" rgba="0 1 0 0.0"/>
            <camera name="wrist_cam" pos="0 -0.030 -0.002" xyaxes="1 0 0 0 0.98 0.18" fovy="65"/>

            <body name="finger_left" pos="-0.044 0 -0.025">
              <joint name="grip_left" type="slide" axis="1 0 0" range="0.0 0.040" damping="6.0"/>
              <geom name="finger_left_geom" type="box" size="0.006 0.011 0.020" material="dark_metal"
                    mass="0.08" friction="1.8 0.01 0.001" solref="0.008 1" solimp="0.95 0.99 0.001"
                    contype="1" conaffinity="1"/>
            </body>
            <body name="finger_right" pos="0.044 0 -0.025">
              <joint name="grip_right" type="slide" axis="-1 0 0" range="0.0 0.040" damping="6.0"/>
              <geom name="finger_right_geom" type="box" size="0.006 0.011 0.020" material="dark_metal"
                    mass="0.08" friction="1.8 0.01 0.001" solref="0.008 1" solimp="0.95 0.99 0.001"
                    contype="1" conaffinity="1"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <equality>
{chr(10).join(extra_eq_xml)}
  </equality>

  <actuator>
    <position name="act_x" joint="ee_x" kp="900" kv="70" forcerange="{-max_f:.2f} {max_f:.2f}"/>
    <position name="act_y" joint="ee_y" kp="900" kv="70" forcerange="{-max_f:.2f} {max_f:.2f}"/>
    <!-- Arm Z gravity (9.42 N) is compensated via qfrc_applied in engine, so act_z is pure payload/contact force -->
    <position name="act_z" joint="ee_z" kp="900" kv="70" forcerange="{-max_f:.2f} {max_f:.2f}"/>
    <position name="act_yaw" joint="ee_yaw" kp="50" kv="7" forcerange="-8 8"/>
    <position name="act_grip_l" joint="grip_left" kp="110" kv="10" forcerange="-10 10"/>
    <position name="act_grip_r" joint="grip_right" kp="110" kv="10" forcerange="-10 10"/>
  </actuator>

  <sensor>
{chr(10).join(sensor_xml)}
  </sensor>
</mujoco>
"""
    return xml
