"""Discrete diffusion for waypoint generation (MDM-style)."""
from uav_path_planning.diffusion.model import WaypointMDM
from uav_path_planning.diffusion.sampling import sample_waypoints

__all__ = ["WaypointMDM", "sample_waypoints"]
