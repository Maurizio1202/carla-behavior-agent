# Behavior Agent for Autonomous Driving in CARLA

An autonomous driving agent for the [CARLA](https://carla.org/) simulator that navigates complex urban routes while respecting traffic rules and safety constraints. Built on CARLA's `BehaviorAgent` and extended with new perception, overtaking, junction and emergency-handling logic.

Developed for the **Autonomous & Connected Vehicles** course, MSc in Computer Engineering, University of Salerno (A.Y. 2025-2026).

## Results

Evaluated with the CARLA Leaderboard metrics on two Town12 routes with adverse weather and dynamic scenarios (obstacles, accidents, pedestrians, cyclists, unregulated junctions).

| Route | Agent | Route Completion | Infraction Penalty | Driving Score |
|---|---|---|---|---|
| Route 1 | Baseline `BehaviorAgent` | 3.62% | – | – |
| Route 1 | **Improved agent** | **100%** | 0.977 | **97.72** |
| Route 4 | Baseline `BehaviorAgent` | 12.23% | – | – |
| Route 4 | **Improved agent** | **100%** | 1.00 | **100.0** |

The improved agent completed both routes with zero collisions, red-light or stop-sign infractions. The only penalty on Route 1 comes from a slightly conservative average speed (92.4% of the surrounding traffic).

## What we added to the baseline

**Perception and obstacle detection**
- Side-lane scanning (`_rightside_obstacle_detected`, `_leftside_obstacle_detected`) using actors' bounding-box vertices to detect vehicles drifting into the ego lane
- Static-obstacle dimensioning (`scan_for_static_obstacles`) so that overtaking covers the whole hazard zone
- Junction conflict prediction (`check_trajectory_conflict`) with directional spatial filtering (left / right / both) in `misc.is_within_distance`
- Deadlock resolution at junctions

**Overtaking and oncoming traffic**
- Oncoming-traffic analysis based on approach angle (dot product)
- Time-based safety check: overtake only if `T_ego + T_safety < T_opposite` (`T_safety` = 2 s)
- Smooth lane-change trajectory generation from standstill (`execute_static_overtake`)

**Traffic rules and safety**
- Refined traffic-light and stop-sign handling to reduce false positives
- Emergency manager for sudden braking and critical situations

**Control tuning**
- Longitudinal PID: K_P = 1.0, K_I = 0.05, K_D = 0.1
- Lateral controller: K_V = 4.5, K_S = 1.5, dt = 0.05 s

## Repository structure

```
agent/
├── basic_autonomous_agent.py   # Leaderboard entry point (sensors, route, run_step)
├── behavior_agent.py           # Decision-making logic (main contribution)
├── basic_agent.py              # Base agent with global and local planners
├── behavior_types.py           # Driving behavior profiles
├── controller.py               # Longitudinal (PID) and lateral control
├── local_planner.py            # Waypoint tracking
├── global_route_planner.py     # Route computation
├── misc.py, utils.py           # Geometry and helper functions
└── config_agent_basic.json     # Sensors, controller gains, target speed
```

## Running

The agent is meant to be run with the [CARLA Leaderboard](https://leaderboard.carla.org/) and ScenarioRunner, using `agent/basic_autonomous_agent.py` as the agent entry point and `agent/config_agent_basic.json` as its configuration. Set `Visualizer_IP` in the config if you want to stream the camera view to a visualizer.

## Team

Maurizio Iandolo · Angelo Infante · Simone Roberto · Vincenzo Pietro Russo

## Credits

The baseline modules derive from the agents shipped with CARLA (© 2018-2020 Computer Vision Center, MIT license); the original copyright headers are kept in each file.
