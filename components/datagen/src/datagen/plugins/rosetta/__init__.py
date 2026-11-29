"""Rosetta converter plugin: `converter: {plugin: rosetta, format: lerobot}` (the pipeline's convert step: one dataset per
split, built from the bags by the dataset component with the robot's Rosetta contract).

Rosetta is the ROS 2 <-> LeRobot bridge (ThirdParty/rosetta): components/dataset/launch.py convert -> revolve-dataset image
(Rosetta's colcon install sourced) -> dataset.cli convert -> dataset/port.py -> rosetta_ros.offline.port -> LeRobot v3.0.
The package imports neither docker nor numpy: the job is loaded when the plugin first runs."""
from . import converter  # noqa: F401  (register the plugin)
