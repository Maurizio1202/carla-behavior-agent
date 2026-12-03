# Copyright (c) 2018-2020 CVC.
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

""" 
Module implementing an autonomous agent navigating a scene, handling 
traffic rules, obstacles, and dynamic interactions with other actors.
"""

import numpy as np
import carla
import math
from basic_agent import BasicAgent
from local_planner import RoadOption
from behavior_types import Cautious, Aggressive, Normal
from misc import (get_speed, positive, is_within_distance, 
                  compute_distance, get_trafficlight_trigger_location)

class BehaviorAgent(BasicAgent):
    """
    The BehaviorAgent plans a path to a destination and handles dynamic 
    scenarios like traffic lights, signs, overtaking, and emergency vehicles.
    """

    def __init__(self, vehicle, behavior='normal', opt_dict={}, map_inst=None, grp_inst=None):
        super().__init__(vehicle, opt_dict=opt_dict, map_inst=map_inst, grp_inst=grp_inst)
        
        # Navigation state
        self._look_ahead_steps = 0
        self._speed = 0
        self._speed_limit = 0
        self._direction = None
        self._incoming_direction = None
        self._incoming_waypoint = None
        self._min_speed = 5
        self._behavior = None
        self._sampling_resolution = 4.5
        
        # Action states
        self._is_overtaking = False
        self._stop_tick_count = 0
        self._is_stop_done = False
        self._prev_stop_actor_id = None
        self._ignored_stop_actor_id = None
        self._exiting_stop_sign = False
        self._overtake_target_point = None
        self._tlight_cache = {}

        # Configuration Parameters 
        
        # Emergency Handling
        self._emerg_sensing_range = 60.0
        self._emerg_min_speed_limit = 0.1
        self._emerg_dv_threshold = 5.0
        self._emerg_stuck_dist = 15.0
        self._emerg_stuck_speed = 15.0
        self._emerg_stuck_dv = 10.0
        self._emerg_lat_margin = 0.8
        self._emerg_brake_gap = 10.0

        # Overtaking Logic
        self._ot_scan_distance = 100.0
        self._ot_buffer_space = 15.0
        self._ot_activation_speed = 3.0
        self._ot_time_margin = 2.0
        self._ot_lane_change_smooth = 10.0
        self._ot_reentry_smooth = 8.0
        self._ot_safe_reentry_vel = 10.0
        
        # Perception Radius
        self._sense_veh_rad = 45.0
        self._sense_bike_rad = 30.0
        self._sense_static_rad = 25.0
        self._sense_pedestrian_rad = 20.0
        
        # Traffic Lights
        self._tl_reaction_dist = 20.0
        self._tl_soft_brake_dist = 20.0
        self._tl_hard_brake_dist = 1.0
        
        # Intersection Handling
        self._junc_scan_dist = 25.0
        self._junc_stuck_speed_lim = 0.5
        self._junc_crossing_vel = 20.0
        self._junc_steer_limit = 0.15
        self._junc_scan_angle_max = 75.0
        self._junc_scan_angle_min = 15.0
        self._junc_turn_vel = 10.0
        
        # General Counters & Thresholds
        self._tailgate_counter_init = 200
        self._stop_wait_duration = 100
        self._lc_min_speed = 10.0

        # Behavior Selection
        self._set_behavior_mode(behavior)

    def _set_behavior_mode(self, mode):
        """
        Sets the agent's behavior style.
        :param mode: String indicating the behavior mode ('cautious', 'aggressive', 'normal')
        """
        if mode == 'cautious':
            self._behavior = Cautious()
        elif mode == 'aggressive':
            self._behavior = Aggressive()
        else: 
            self._behavior = Normal()
            
    def _check_emergency_type(self, actor):
        """
        Identifies if an actor is an emergency responder.
        :param actor: carla.Actor instance to check
        :return: True if the actor is an emergency responder, False otherwise
        """
        tid = actor.type_id.lower()
        return any(x in tid for x in ["police", "ambulance", "fire"])
    
    def handle_emergency_situations(self, actors_nearby):
        """
        Scans for emergency vehicles and decides if the agent needs to yield.
        :param actors_nearby: List of nearby actors to evaluate
        """
        ego_trans = self._vehicle.get_transform()
        my_speed = get_speed(self._vehicle)
        
        emerg_vehicles = [v for v in actors_nearby if self._check_emergency_type(v)]
        
        for ev in emerg_vehicles:
            ev_speed = get_speed(ev)
            separation = compute_distance(self._vehicle.get_location(), ev.get_location())
            
            if ev_speed < self._emerg_min_speed_limit:
                continue

            speed_diff = ev_speed - my_speed

            if separation < self._emerg_stuck_dist and ev_speed < self._emerg_stuck_speed:
                if speed_diff < self._emerg_stuck_dv: 
                    continue 

            if speed_diff < self._emerg_dv_threshold:
                continue

            if separation > self._emerg_sensing_range:
                continue
                
            is_tailing = is_within_distance(
                ev.get_transform(), 
                ego_trans, 
                max_distance=self._emerg_sensing_range,
                angle_interval=[150, 210] 
            )
            
            if is_tailing:
                print(f"[EMERGENCY] Yielding to {ev.type_id} (Delta V: {speed_diff:.1f}, Dist: {separation:.1f})")
                return True
                    
        return False

    def _update_information(self):
        """
        This method updates the information regarding the ego
        vehicle based on the surrounding world.
        """
        self._speed = get_speed(self._vehicle)
        self._speed_limit = self._vehicle.get_speed_limit()
        self._local_planner.set_speed(self._speed_limit)
        self._direction = self._local_planner.target_road_option
        if self._direction is None:
            self._direction = RoadOption.LANEFOLLOW

        self._look_ahead_steps = int((self._speed_limit) / 10)

        self._incoming_waypoint, self._incoming_direction = self._local_planner.get_incoming_waypoint_and_direction(
            steps=self._look_ahead_steps)
        if self._incoming_direction is None:
            self._incoming_direction = RoadOption.LANEFOLLOW

    def _apply_rotation(self, vec3d, angle_deg):
        """
        Rotates a 3D vector by a specific angle around Z-axis.
        :param vec3d: carla.Vector3D to rotate
        :param angle_deg: rotation angle in degrees
        """
        rads = math.radians(angle_deg)
        cos_a = math.cos(rads)
        sin_a = math.sin(rads)
        
        nx = cos_a * vec3d.x - sin_a * vec3d.y
        ny = sin_a * vec3d.x - cos_a * vec3d.y
        return carla.Vector3D(nx, ny, vec3d.z)

    def _map_traffic_light_area(self, tl_actor):
        """
        Computes the bounding waypoints for a traffic light trigger volume.
        :param tl_actor: carla.Actor instance of the traffic light
        """
        tl_trans = tl_actor.get_transform()
        base_yaw = tl_trans.rotation.yaw
        
        center_loc = tl_trans.transform(tl_actor.trigger_volume.location)
        extent = tl_actor.trigger_volume.extent
        
        x_range = np.arange(-0.9 * extent.x, 0.9 * extent.x, 1.0)
        
        world_points = []
        for x_step in x_range:
            rotated_offset = self._apply_rotation(carla.Vector3D(x_step, 0, extent.z), base_yaw)
            final_pos = center_loc + carla.Location(x=rotated_offset.x, y=rotated_offset.y)
            world_points.append(final_pos)

        unique_wps = []
        for pt in world_points:
            wp = self._map.get_waypoint(pt)
            if not unique_wps or unique_wps[-1].road_id != wp.road_id or unique_wps[-1].lane_id != wp.lane_id:
                unique_wps.append(wp)

        final_wps = []
        for raw_wp in unique_wps:
            curr_wp = raw_wp
            while not curr_wp.is_intersection:
                nxt = curr_wp.next(0.5)
                if nxt and not nxt[0].is_intersection:
                    curr_wp = nxt[0]
                else:
                    break
            final_wps.append(curr_wp)

        for wp in final_wps:
            self._world.debug.draw_point(wp.transform.location + carla.Location(z=1), life_time=60)

        return final_wps

    def _check_tl_influence(self, lights_nearby=None, check_dist=None):
        """
        Checks if the ego vehicle is constrained by a red light.
        :param lights_nearby: Optional list of traffic light actors to consider
        :param check_dist: Optional distance threshold for relevance checking
        """
        if self._ignore_traffic_lights:
            return False, None

        if lights_nearby is None:
            lights_nearby = self._world.get_actors().filter("*traffic_light*")

        limit_dist = check_dist if check_dist else self._base_tlight_threshold

        if self._last_traffic_light:
            if self._last_traffic_light.state != carla.TrafficLightState.Red:
                self._last_traffic_light = None
            else:
                return True, self._last_traffic_light

        ego_loc = self._vehicle.get_location()
        ego_wp = self._map.get_waypoint(ego_loc)

        for tl in lights_nearby:
            if tl.id in self._tlight_cache:
                trigger_wps = self._tlight_cache[tl.id]
            else:
                trigger_wps = self._map_traffic_light_area(tl)
                self._tlight_cache[tl.id] = trigger_wps
            
            is_relevant = False
            target_wp = None
            
            for wp in trigger_wps:
                if wp.road_id == ego_wp.road_id and wp.lane_id == ego_wp.lane_id:
                    if is_within_distance(wp.transform, self._vehicle.get_transform(), limit_dist, [0, 90]):
                         is_relevant = True
                         target_wp = wp
                         break
            
            if not is_relevant:
                continue

            if tl.state == carla.TrafficLightState.Red:
                self._last_traffic_light = tl
                self._lights_map[tl.id] = target_wp
                return True, tl

        return False, None

    def traffic_light_manager(self, all_lights):
        """
        High-level manager for traffic light logic.
        :param all_lights: List of all traffic light actors in the environment
        """
        my_vel = get_speed(self._vehicle)
        dynamic_threshold = max(self._base_tlight_threshold, my_vel * 0.5 + 35.0)
        
        is_red, active_light = self._check_tl_influence(all_lights, check_dist=dynamic_threshold)
        
        if is_red:
            print(f"[Traffic Light] Holding for RED light ID: {active_light.id}")
        return is_red, active_light

    def _tailgating(self, waypoint, vehicle_list):

        """
        Manages tailgating situations by attempting lane changes.
        :param waypoint: current waypoint of the ego vehicle
        :param vehicle_list: list of nearby vehicles to consider
        """

        left_turn = waypoint.left_lane_marking.lane_change
        right_turn = waypoint.right_lane_marking.lane_change

        left_wpt = waypoint.get_left_lane()
        right_wpt = waypoint.get_right_lane()

        behind_vehicle_state, behind_vehicle, _ = self._vehicle_obstacle_detected(vehicle_list, max(
            self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, low_angle_th=160)
        if behind_vehicle_state and self._speed < get_speed(behind_vehicle):
            if (right_turn == carla.LaneChange.Right or right_turn ==
                    carla.LaneChange.Both) and waypoint.lane_id * right_wpt.lane_id > 0 and right_wpt.lane_type == carla.LaneType.Driving:
                new_vehicle_state, _, _ = self._vehicle_obstacle_detected(vehicle_list, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, lane_offset=1)
                if not new_vehicle_state:
                    print("Tailgating, moving to the right!")
                    end_waypoint = self._local_planner.target_waypoint
                    self._behavior.tailgate_counter = self._tailgate_counter_init
                    self.set_destination(end_waypoint.transform.location,
                                         right_wpt.transform.location)
            elif left_turn == carla.LaneChange.Left and waypoint.lane_id * left_wpt.lane_id > 0 and left_wpt.lane_type == carla.LaneType.Driving:
                new_vehicle_state, _, _ = self._vehicle_obstacle_detected(vehicle_list, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, lane_offset=-1)
                if not new_vehicle_state:
                    print("Tailgating, moving to the left!")
                    end_waypoint = self._local_planner.target_waypoint
                    self._behavior.tailgate_counter = self._tailgate_counter_init
                    self.set_destination(end_waypoint.transform.location,
                                         left_wpt.transform.location)

    def collision_and_car_avoid_manager(self, wp, vehicles_nearby):

        """
        method to manage vehicle collision and avoidance
        :param wp: current waypoint of the ego vehicle
        :param vehicles_nearby: list of nearby vehicles to consider for collision avoidance
        """

        ego_loc = wp.transform.location
        candidates = [v for v in vehicles_nearby 
                      if v.get_location().distance(ego_loc) < self._sense_veh_rad 
                      and v.id != self._vehicle.id 
                      and v.type_id not in self._bicycle_list]
        
        if self._direction == RoadOption.CHANGELANELEFT:
            vehicle_state, vehicle, distance = self._vehicle_obstacle_detected(
                candidates, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, lane_offset=-1)
        elif self._direction == RoadOption.CHANGELANERIGHT:
            vehicle_state, vehicle, distance = self._vehicle_obstacle_detected(
                candidates, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=180, lane_offset=1)
        else:
            vehicle_state, vehicle, distance = self._vehicle_obstacle_detected(
                candidates, max(
                    self._behavior.min_proximity_threshold, self._speed_limit / 3), up_angle_th=30)

        if not vehicle_state and self._direction == RoadOption.LANEFOLLOW \
                and not wp.is_junction and self._speed > self._lc_min_speed \
                and self._behavior.tailgate_counter == 0:
            self._tailgating(wp, candidates)

        return vehicle_state, vehicle, distance
    
    def monitor_bicycle_collisions(self, wp, cyclists_nearby):
        """
        Scans for bicycles.
        :param wp: current waypoint of the ego vehicle
        :param cyclists_nearby: list of nearby cyclists to consider for collision avoidance
        """
        ego_loc = self._vehicle.get_location()
        candidates = [b for b in cyclists_nearby 
                      if b.get_location().distance(ego_loc) <= self._sense_bike_rad 
                      and b.id != self._vehicle.id 
                      and b.type_id in self._bicycle_list]

        threshold = self._behavior.min_proximity_threshold
        limit_check = self._speed_limit / 2

        if self._direction == RoadOption.CHANGELANELEFT:
            return self._bicycle_obstacle_detected(candidates, max(threshold, limit_check), up_angle_th=180, lane_offset=-1)
        
        elif self._direction == RoadOption.CHANGELANERIGHT:
            return self._bicycle_obstacle_detected(candidates, max(threshold, limit_check), up_angle_th=180, lane_offset=1)
        
        else:
            b_state, bike, dist, b_dir = self._bicycle_obstacle_detected(
                candidates, max(threshold, self._speed_limit / 3), up_angle_th=135
            )

            if not b_state and self._direction == RoadOption.LANEFOLLOW \
                    and not wp.is_junction \
                    and self._speed > self._lc_min_speed \
                    and self._behavior.tailgate_counter == 0:
                self._tailgating(wp, cyclists_nearby)

            return b_state, bike, dist, b_dir

    def scan_for_static_obstacles(self, props_nearby, scan_dist=None):
        """
        Detects debris or static objects in the lane.
        :param props_nearby: list of nearby static props to consider for obstacle detection
        :param scan_dist: Optional distance threshold for scanning
        """
        limit = scan_dist if scan_dist is not None else self._sense_static_rad
        
        valid_props = [o for o in props_nearby if "dirtdebris" not in o.type_id]
        
        ego_loc = self._vehicle.get_location()
        ego_wp = self._map.get_waypoint(ego_loc)
        ego_fwd = ego_wp.transform.get_forward_vector()
        ego_vec = np.array([ego_fwd.x, ego_fwd.y])
        
        detected_objects = []
        
        for prop in valid_props:
            p_loc = prop.get_location()
            p_wp = self._map.get_waypoint(p_loc, lane_type=carla.LaneType.Any)
            
            if p_wp.road_id != ego_wp.road_id or p_wp.lane_id != ego_wp.lane_id:
                continue
            
            p_dist = p_loc.distance(ego_loc)
            
            to_prop = np.array([p_loc.x - ego_loc.x, p_loc.y - ego_loc.y])
            prop_norm = np.linalg.norm(to_prop)
            
            dot_p = np.dot(to_prop, ego_vec)
            angle_rad = np.arccos(dot_p / (prop_norm * np.linalg.norm(ego_vec) + 1e-5))
            
            if p_dist <= limit and np.degrees(angle_rad) <= 90.0:
                detected_objects.append((prop, p_dist))

        detected_objects.sort(key=lambda x: x[1])

        total_len = 0.0
        found = False
        target = None
        d_to_target = None

        if len(detected_objects) >= 2:
            found = True
            target = detected_objects[0][0]
            d_to_target = detected_objects[0][1]
            last_obj = detected_objects[-1][0]
            total_len = target.get_location().distance(last_obj.get_location())
            print(f"Static Obstacle Block Detected: Length {total_len:.2f} m")

        elif len(detected_objects) == 1:
            found = True
            target = detected_objects[0][0]
            d_to_target = detected_objects[0][1]
            bb = target.bounding_box
            total_len = max(bb.extent.x, bb.extent.y) * 2 + 1.0
            print(f"Single Static Obstacle Detected: Est. Length {total_len:.2f} m")

        return found, target, d_to_target, total_len

    def _check_oncoming_traffic(self, vehicles_nearby, check_radius=None):
        """
        Scans the opposite lane for oncoming cars.
        :param vehicles_nearby: list of nearby vehicles to consider
        :param check_radius: Optional distance threshold for scanning
        """
        radius = check_radius if check_radius is not None else self._ot_scan_distance
        
        ego_loc = self._vehicle.get_location()
        ego_wp = self._map.get_waypoint(ego_loc)
        
        opp_lane = -ego_wp.lane_id
        curr_road = ego_wp.road_id
        
        closest_threat = None
        min_d = float("inf")
        
        ego_fwd = np.array([ego_wp.transform.get_forward_vector().x, ego_wp.transform.get_forward_vector().y])

        for v in vehicles_nearby:
            if v.id == self._vehicle.id: continue
            
            v_loc = v.get_location()
            v_wp = self._map.get_waypoint(v_loc, lane_type=carla.LaneType.Driving)
            
            if v_wp.road_id == curr_road and v_wp.lane_id == opp_lane:
                d = ego_loc.distance(v_loc)
                if d < radius:
                    to_veh = np.array([v_loc.x - ego_loc.x, v_loc.y - ego_loc.y])
                    dot_v = np.dot(to_veh, ego_fwd)
                    angle = np.degrees(np.arccos(dot_v / (np.linalg.norm(to_veh) * np.linalg.norm(ego_fwd) + 1e-5)))

                    if angle < 120.0 and d < min_d:
                        closest_threat = v
                        min_d = d
        
        return (closest_threat is not None), closest_threat, min_d

    def is_overtake_safe(self, obst_len, obst_dist, vehicles_nearby):
        """Calculates if overtaking is viable given traffic conditions.
        :param obst_len: Length of the obstacle to overtake
        :param obst_dist: Distance to the obstacle
        :param vehicles_nearby: List of nearby vehicles to consider
        """
        maneuver_dist = obst_dist + obst_len + self._ot_buffer_space
        
        target_ms = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist]) / 3.6
        curr_ms = get_speed(self._vehicle) / 3.6
        
        if curr_ms < self._ot_activation_speed:
            est_speed = max(1.0, target_ms * 0.6)
        else:
            est_speed = max(1.0, target_ms * 0.9)
            
        time_to_complete = maneuver_dist / est_speed
        
        has_threat, threat_veh, threat_dist = self._check_oncoming_traffic(vehicles_nearby, self._ot_scan_distance)

        if not has_threat or threat_veh is None:
            return True
        
        safety_gap = threat_dist - maneuver_dist
        if safety_gap < 0:
            print(f"[OVERTAKE] Aborted: Oncoming vehicle collision risk ({threat_dist:.1f}m)")
            return False

        threat_speed = (get_speed(threat_veh) + 2.0) / 3.6
        time_to_collision = safety_gap / max(1.0, threat_speed)

        print(f"[OVERTAKE] Sim: Ego Time {time_to_complete:.2f}s vs Threat Time {time_to_collision:.2f}s")
        
        return (time_to_complete + self._ot_time_margin) < time_to_collision

    def execute_static_overtake(self, start_wp, obj_len, obj_dist, side='left'):
        """Generates the trajectory to bypass a static object.
        :param start_wp: Starting waypoint for the maneuver
        :param obj_len: Length of the obstacle to overtake
        :param obj_dist: Distance to the obstacle
        :param side: Side to perform the overtaking ('left' or 'right')
        """
        self._is_overtaking = True
        
        ego_pos = self._vehicle.get_location()
        fwd_vec = self._vehicle.get_transform().get_forward_vector()
        
        clearance_dist = obj_dist + (obj_len / 2.0)
        self._overtake_target_point = carla.Location(
            x = ego_pos.x + (fwd_vec.x * clearance_dist),
            y = ego_pos.y + (fwd_vec.y * clearance_dist),
            z = ego_pos.z
        )

        previous_queue = self._local_planner._waypoints_queue
        
        reentry_start = clearance_dist + 2.0
        smooth_lc = self._ot_lane_change_smooth
        
        print(f"[OVERTAKE] Maneuver initiated.")
        
        dist_straight_needed = max(2.0, reentry_start - smooth_lc)
        
        outbound_path = self._generate_lane_change_path(
            start_wp, 
            direction=side, 
            distance_same_lane=0.0, 
            lane_change_distance=smooth_lc, 
            lane_changes=1, 
            distance_other_lane=dist_straight_needed, 
            step_distance=2
        )

        if outbound_path and len(outbound_path) > 2:
            outbound_path = outbound_path[2:]

        inbound_path = None
        if outbound_path:
            return_side = 'right' if side == 'left' else 'left'
            
            inbound_path = self._generate_lane_change_path(
                outbound_path[-1][0], 
                direction=return_side, 
                distance_same_lane=0.0, 
                lane_change_distance=self._ot_reentry_smooth, 
                lane_changes=1, 
                distance_other_lane=0.0, 
                step_distance=2, 
                two_way_street=False
            )

        if inbound_path:
            full_maneuver = outbound_path + inbound_path
            
            old_wps_only = [x[0] for x in previous_queue]
            rejoin_idx = self._global_planner._find_closest_in_list(full_maneuver[-1][0], old_wps_only)
            
            for k in range(rejoin_idx, len(old_wps_only)):
                full_maneuver.append(self._local_planner._waypoints_queue[k])
                
            self._local_planner.set_global_plan(full_maneuver)

    def pedestrian_avoid_manager(self, wp, walkers_nearby):

        """
        method to manage pedestrian collision and avoidance
        :param wp: current waypoint of the ego vehicle
        :param walkers_nearby: list of nearby pedestrians to consider for collision avoidance
        """

        ego_loc = wp.transform.location
        walker_list = [w for w in walkers_nearby if w.get_location().distance(ego_loc) < self._sense_pedestrian_rad]

        if self._direction == RoadOption.CHANGELANELEFT:
            walker_state, walker, distance, is_affecting = self._pedestrian_obstacle_detected(walker_list, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=90, lane_offset=-1)
        elif self._direction == RoadOption.CHANGELANERIGHT:
            walker_state, walker, distance, is_affecting = self._pedestrian_obstacle_detected(walker_list, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 2), up_angle_th=90, lane_offset=1)
        else:
            walker_state, walker, distance, is_affecting = self._pedestrian_obstacle_detected(walker_list, max(
                self._behavior.min_proximity_threshold, self._speed_limit / 3), up_angle_th=60)

        return walker_state, walker, distance, is_affecting
    
    def car_following_manager(self, vehicle, distance, debug=False):

        """
        method to manage car following behavior
        :param vehicle: the vehicle to follow
        :param distance: distance to the vehicle
        :param debug: flag to enable debug mode
        """

        vehicle_speed = get_speed(vehicle)
        delta_v = max(1, (self._speed - vehicle_speed) / 3.6)
        ttc = distance / delta_v if delta_v != 0 else distance / np.nextafter(0., 1.)

        if self._behavior.safety_time > ttc > 0.0:
            target_speed = min([
                positive(vehicle_speed - self._behavior.speed_decrease),
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug)

        elif 2 * self._behavior.safety_time > ttc >= self._behavior.safety_time:
            target_speed = min([
                max(self._min_speed, vehicle_speed),
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug)
        else:
            target_speed = min([
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug)

        return control
    
    def perform_stop(self, dist_to_target, brake_start=15.0, hard_brake_lim=4.0):
        """
        Generates a braking control command.
        :param dist_to_target: Distance to the stopping point
        :param brake_start: Distance at which to start braking
        :param hard_brake_lim: Distance at which to apply maximum braking
        """
        ctrl = carla.VehicleControl()
        ctrl.throttle = 0.0
        ctrl.hand_brake = False
        ctrl.steer = self._local_planner._vehicle_controller.past_steering

        if self._speed < 0.5:
            ctrl.brake = 0.3
            return ctrl
        
        if dist_to_target < hard_brake_lim + 1.5:
            return self.emergency_stop()
        
        if dist_to_target < brake_start:
            v_factor = min(self._speed / 10.0, 1.0)
            d_factor = max(0.0, (brake_start - dist_to_target) / (brake_start - hard_brake_lim))
            brake_val = min(0.8, max(0.1, d_factor * v_factor))
            ctrl.brake = brake_val
            return ctrl
            
        ctrl.brake = 0.0
        return ctrl

    def _is_safe_to_pass_bike(self, cycle_actor, cycle_dir):
        """
        Checks lateral clearance for passing a bicycle.
        :param cycle_actor: carla.Actor instance of the bicycle
        :param cycle_dir: Direction the bicycle is moving 
        """
        my_width = 2 * self._vehicle.bounding_box.extent.y
        c_loc = cycle_actor.get_location()

        if cycle_dir != "straight":
            return False

        c_wp = self._map.get_waypoint(c_loc, lane_type=carla.LaneType.Driving)
        
        r_vec = c_wp.transform.get_right_vector()
        l_vec = carla.Vector3D(-r_vec.x, -r_vec.y, -r_vec.z)
        
        lane_edge = c_wp.transform.location + carla.Location(x=0.5 * c_wp.lane_width * l_vec.x, y=0.5 * c_wp.lane_width * l_vec.y)
        
        clearance = c_loc.distance(lane_edge)
        return (my_width + 0.1) < clearance

    def scan_stop_signs(self, scan_radius=25.0, signs_nearby=None):
        """
        Detects stop signs based on road ID and orientation alignment.
        Replaces the old stop_signal_detection logic with optimized naming.
        :param scan_radius: Distance threshold for considering stop signs
        :param signs_nearby: Optional list of stop sign actors to consider
        """
        if signs_nearby is None:
            signs_nearby = self._world.get_actors().filter("*stop*")

        my_loc = self._vehicle.get_location()
        my_trans = self._vehicle.get_transform()
        my_fwd = my_trans.get_forward_vector()
        my_wp = self._map.get_waypoint(my_loc)

        for sign_actor in signs_nearby:
            trig_pos = get_trafficlight_trigger_location(sign_actor)
            trig_wp = self._map.get_waypoint(trig_pos)

            if trig_wp.road_id != my_wp.road_id:
                continue

            sign_fwd = trig_wp.transform.get_forward_vector()
            heading_alignment = (my_fwd.x * sign_fwd.x) + (my_fwd.y * sign_fwd.y)
            
            if heading_alignment < 0:
                continue

            dist_to_sign = compute_distance(my_loc, trig_pos)
            if dist_to_sign > scan_radius:
                continue

            if dist_to_sign < 3.0:
                return True, sign_actor, dist_to_sign

            vec_to_sign = trig_pos - my_loc
            position_alignment = (my_fwd.x * vec_to_sign.x) + (my_fwd.y * vec_to_sign.y)
            
            if position_alignment <= 0:
                continue

            return True, sign_actor, dist_to_sign

        return False, None, -1.0

    def predict_actor_route(self, actor, ticks=3):
        """
        Estimates where another actor is going.
        Uses the current waypoint and projects forward to determine the likely route (straight, left, right).
        :param actor: carla.Actor instance of the target actor
        :param ticks: Number of waypoints to project forward for prediction
        """
        trace = []
        curr = self._map.get_waypoint(actor.get_location())
        trace.append(curr)

        for _ in range(ticks):
            nxt = curr.next(2.0)
            if not nxt: break
            curr = nxt[0]
            trace.append(curr)

        if len(trace) < 2:
            return trace[-1], RoadOption.VOID

        start = trace[0]
        end = trace[1]
        decision = RoadOption.LANEFOLLOW

        if start.road_id != end.road_id:
            v_start = start.transform.get_forward_vector()
            v_end = end.transform.location - start.transform.location
            
            dot = v_start.x * v_end.x + v_start.y * v_end.y + v_start.z * v_end.z
            mag_s = math.sqrt(v_start.x**2 + v_start.y**2 + v_start.z**2)
            mag_e = math.sqrt(v_end.x**2 + v_end.y**2 + v_end.z**2)
            
            if mag_s != 0 and mag_e != 0:
                ang_cos = max(-1.0, min(1.0, dot / (mag_s * mag_e)))
                deg = math.degrees(math.acos(ang_cos))

                if deg > 120: decision = RoadOption.LEFT
                elif deg > 35: decision = RoadOption.RIGHT
                else: decision = RoadOption.STRAIGHT
            else:
                return end, RoadOption.LANEFOLLOW

        return end, decision

    def check_trajectory_conflict(self, my_opt, other_actor, other_opt, from_stop=False):
        """
        Analyzes if the ego vehicle and another actor will collide at a junction.
        :param my_opt: Intended maneuver of the ego vehicle (RoadOption)
        :param other_actor: carla.Actor instance of the other vehicle
        :param other_opt: Intended maneuver of the other vehicle (RoadOption)
        :param from_stop: Whether the ego vehicle is starting from a stop (affects priority rules)
        """
        if get_speed(other_actor) < 1.0:
            if not is_within_distance(other_actor.get_transform(), self._vehicle.get_transform(), 3.0):
                return False

        me_t = self._vehicle.get_transform()
        them_t = other_actor.get_transform()

        if my_opt in [RoadOption.STRAIGHT, RoadOption.LANEFOLLOW]:
            if from_stop:
                if is_within_distance(them_t, me_t, 10.0, [60, 120], 'left'): return True
                if is_within_distance(them_t, me_t, 10.0, [15, 75], 'right'): return True
            else:
                # Normal flow
                if other_opt == RoadOption.LEFT:
                    if is_within_distance(them_t, me_t, 10.0, [0, 45], 'both'): return True
                if other_opt == RoadOption.RIGHT:
                    if is_within_distance(them_t, me_t, 10.0, [45, 135], 'right'): return True

        # Left Turn logic
        elif my_opt == RoadOption.LEFT:
            threatening_moves = [RoadOption.STRAIGHT, RoadOption.LANEFOLLOW, RoadOption.RIGHT]
            if not from_stop and other_opt not in threatening_moves:
                return False
            if is_within_distance(them_t, me_t, 15.0, [0, 120], 'both'): return True

        # Right Turn logic
        elif my_opt == RoadOption.RIGHT:
            if from_stop:
                if other_opt == RoadOption.STRAIGHT:
                    if is_within_distance(them_t, me_t, 10.0, [60, 120], 'left'): return True
            else:
                if get_speed(other_actor) > 15.0:
                    if is_within_distance(them_t, me_t, 10.0, [0, 45], 'both'): return True

        return False 

    def run_step(self, debug=False):
        """
        Main method to be called every tick. It updates the vehicle's state, processes perceptions, and decides on the appropriate action.
        :param debug: Flag to enable debug mode for additional information
        """
        self._update_information()
        
        if self._behavior.tailgate_counter > 0:
            self._behavior.tailgate_counter -= 1

        ego_loc = self._vehicle.get_location()
        current_wp = self._map.get_waypoint(ego_loc)

        print(f"[BEHAVIOR] Vel: {self._speed:.1f}/{self._speed_limit:.1f} | Dir: {self._direction.name} | Lane: {current_wp.lane_id}")

        # Perception phase
        all_actors = self._world.get_actors()
        nearby_vehicles = all_actors.filter("*vehicle*")
        nearby_walkers = all_actors.filter("*walker.pedestrian*")
        nearby_props = all_actors.filter("*static.prop*")
        nearby_stops = all_actors.filter("*stop*")
        nearby_lights = all_actors.filter("*traffic_light*")

        # Emergency Vehicles
        if self.handle_emergency_situations(nearby_vehicles):
            self._local_planner._vehicle_controller._lat_controller.set_offset(self._emerg_lat_margin)
            return self.perform_stop(self._emerg_brake_gap, brake_start=self._emerg_brake_gap)

        # Obstacle Detection
        static_found, static_obj, static_dist, static_len = self.scan_for_static_obstacles(nearby_props)
        bike_risk, bike_actor, bike_dist, bike_dir = self.monitor_bicycle_collisions(current_wp, nearby_vehicles)
        car_risk, car_actor, car_dist = self.collision_and_car_avoid_manager(current_wp, nearby_vehicles)
        
        # Side Obstacles 
        r_obs_data = self._rightside_obstacle_detected(current_wp, max_distance=50.0)
        r_obs_risk, r_obs_actor, r_obs_dist = r_obs_data[0] if r_obs_data else (False, None, -1)
        
        l_obs_data = self._leftside_obstacle_detected(current_wp, max_distance=20.0)
        l_obs_risk, _, _ = l_obs_data[0] if l_obs_data else (False, None, -1)

        # Environment Sensing
        tl_red, active_tl = self.traffic_light_manager(nearby_lights)
        sign_stop, sign_actor, sign_dist = self.scan_stop_signs(scan_radius=15.0, signs_nearby=nearby_stops)
        walker_risk, walker_actor, walker_dist, walker_impacting = self.pedestrian_avoid_manager(current_wp, nearby_walkers)

        # Static Obstacle 
        if static_found:
            obs_wp = self._map.get_waypoint(static_obj.get_location())
            if self.is_overtake_safe(static_len, static_dist, nearby_vehicles) and obs_wp is not None:
                self.execute_static_overtake(current_wp, static_len, static_dist, side='left')
                return self._local_planner.run_step(debug=debug)
            else:
                return self.perform_stop(static_dist, brake_start=25.0, hard_brake_lim=8.0)

        # Car Following
        if car_risk and not self._is_overtaking:
            real_dist = car_dist - max(car_actor.bounding_box.extent.y, car_actor.bounding_box.extent.x) - max(self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
            
            if current_wp.is_junction and real_dist > 5.0:
                v_target = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist, 20])
                self._local_planner.set_speed(v_target)
                return self._local_planner.run_step(debug=debug)

            if self._behavior.braking_distance < real_dist < 10.0:
                return self.perform_stop(real_dist, brake_start=10.0)
            elif real_dist < self._behavior.braking_distance:
                return self.emergency_stop()
            
            return self.car_following_manager(car_actor, real_dist, debug=debug)

        if self._exiting_stop_sign and not current_wp.is_junction:
            lookahead = current_wp.next(15.0)
            if not any(w.is_junction for w in lookahead):
                self._exiting_stop_sign = False

        if sign_actor and sign_actor.id == self._ignored_stop_actor_id:
            sign_stop = False

        # Stop Signs
        if sign_stop:
            if sign_actor and sign_actor.id != self._prev_stop_actor_id:
                self._is_stop_done = False
                self._stop_tick_count = 0
                self._prev_stop_actor_id = sign_actor.id

            stop_limit = max(self._behavior.braking_distance * 0.6, 3.0)

            if sign_dist < stop_limit:
                if round(self._speed, 1) == 0.0:
                    if not self._is_stop_done:
                        self._stop_tick_count += 1
                        if self._stop_tick_count >= self._stop_wait_duration:
                            self._is_stop_done = True
                            self._ignored_stop_actor_id = self._prev_stop_actor_id
                            self._exiting_stop_sign = True
                return self.emergency_stop()
            else:
                if self._is_stop_done and sign_dist > self._behavior.braking_distance:
                    self._stop_tick_count = 0
                    self._is_stop_done = False
                    self._prev_stop_actor_id = None

                if car_risk and car_dist < sign_dist + 1:
                    real_dist = car_dist - max(car_actor.bounding_box.extent.y, car_actor.bounding_box.extent.x) - max(self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
                    if real_dist < self._behavior.braking_distance:
                        return self.emergency_stop()
                    else:
                        self.car_following_manager(car_actor, car_dist, debug=debug)
                        return self._local_planner.run_step(debug=debug)
                else:
                    v_target = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist, 20])
                    self._local_planner.set_speed(v_target)
                    self._local_planner._vehicle_controller._lat_controller.set_offset(0.0) 
                    return self._local_planner.run_step(debug=debug)

        # Traffic Lights
        if tl_red:
            if active_tl.id in self._lights_map:
                stop_loc = self._lights_map[active_tl.id].transform.location
            else:
                stop_loc = get_trafficlight_trigger_location(active_tl)

            dist_tl = compute_distance(ego_loc, stop_loc)
            final_dist = dist_tl - self._vehicle.bounding_box.extent.x

            if final_dist >= self._tl_reaction_dist:
                ratio = min(1.0, 20.0 / final_dist)
                self._local_planner.set_speed(min([self._behavior.max_speed * ratio, 20.0]))
                return self._local_planner.run_step(debug=debug)
            
            elif 2.0 < final_dist < self._tl_reaction_dist:
                return self.perform_stop(final_dist, brake_start=self._tl_soft_brake_dist, hard_brake_lim=self._tl_hard_brake_dist)
            
            else:
                return self.emergency_stop()

        # Pedestrians
        if walker_risk:
            real_dist = walker_dist - max(walker_actor.bounding_box.extent.y, walker_actor.bounding_box.extent.x) - max(self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
            if (real_dist < self._behavior.braking_distance) and walker_impacting:
                return self.emergency_stop()
            else:
                v_target = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist])
                self._local_planner.set_speed(v_target / 2)
                return self._local_planner.run_step(debug=debug)

        # Bicycles
        if bike_risk:
            real_dist = bike_dist - max(bike_actor.bounding_box.extent.y, bike_actor.bounding_box.extent.x) - max(self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
            if bike_dir == "straight":
                if self._is_safe_to_pass_bike(bike_actor, bike_dir):
                    v_target = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist])
                    self._local_planner.set_speed(v_target)
                    self._local_planner._vehicle_controller._lat_controller.set_offset(-0.9)
                    return self._local_planner.run_step(debug=debug)
                elif real_dist < self._behavior.braking_distance:
                    return self.emergency_stop()
            else:
                if real_dist < self._behavior.braking_distance:
                    return self.emergency_stop()
                else:
                    v_target = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist])
                    self._local_planner.set_speed(v_target / 2)
                    return self._local_planner.run_step(debug=debug)

        # Lateral Obstacles 
        if r_obs_risk and not self._is_overtaking:
            clearance = r_obs_dist - r_obs_actor.bounding_box.extent.x - self._vehicle.bounding_box.extent.x
            
            if len(r_obs_data) == 1:
                obs_total_len = (max(r_obs_actor.bounding_box.extent.x, r_obs_actor.bounding_box.extent.y) * 2) + 2.0
            else:
                first_v = r_obs_data[0][1]
                last_v = r_obs_data[-1][1]
                gap = first_v.get_location().distance(last_v.get_location())
                len1 = max(first_v.bounding_box.extent.x, first_v.bounding_box.extent.y)
                len2 = max(last_v.bounding_box.extent.x, last_v.bounding_box.extent.y)
                obs_total_len = gap + len1 + len2 + 2.0

            if self.is_overtake_safe(obs_total_len, r_obs_dist, nearby_vehicles):
                self.execute_static_overtake(current_wp, obs_total_len, r_obs_dist, side='left')
                return self._local_planner.run_step(debug=debug)
            
            elif clearance < self._behavior.braking_distance:
                return self.emergency_stop()
            else:
                v_target = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist, 25])
                self._local_planner.set_speed(v_target)
                return self._local_planner.run_step(debug=debug)

        elif l_obs_risk and not self._is_overtaking:
            self._local_planner._vehicle_controller._lat_controller.set_offset(0.8)
            v_target = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist])
            self._local_planner.set_speed(v_target)
            return self._local_planner.run_step(debug=debug)
        
        elif not r_obs_risk:
            self._is_overtaking = False
            self._overtake_target_point = None

        # Intersections / Junctions
        if current_wp.is_junction:
            print(f"[Junction] Monitoring constraints.")

            junction_cars = [v for v in nearby_vehicles 
                             if v.id != self._vehicle.id 
                             and self._map.get_waypoint(v.get_location()).is_junction 
                             and v.get_location().distance(ego_loc) < self._junc_scan_dist]
            
            intent = self._incoming_direction

            curr_steer = self._vehicle.get_control().steer
            s_lim = self._junc_steer_limit

            if curr_steer < -s_lim:
                self._local_planner._vehicle_controller._lat_controller.set_offset(-0.5)
            elif curr_steer >= s_lim:
                self._local_planner._vehicle_controller._lat_controller.set_offset(0.5)
            else:
                self._local_planner._vehicle_controller._lat_controller.set_offset(0.0)

            print(f"[Junction] Intent: {intent.name}, Threats: {len(junction_cars)}")
            
            for threat_v in junction_cars:
                _, threat_opt = self.predict_actor_route(threat_v)
                if threat_opt is None: continue
                
                if self.check_trajectory_conflict(intent, threat_v, threat_opt, self._exiting_stop_sign):
                    
                    s1 = get_speed(self._vehicle)
                    s2 = get_speed(threat_v)
                    d_sep = self._vehicle.get_location().distance(threat_v.get_location())

                    if s1 < self._junc_stuck_speed_lim and s2 < self._junc_stuck_speed_lim and d_sep > 3.0:
                        self._local_planner.set_speed(self._junc_crossing_vel) 
                        creeping_ctrl = self._local_planner.run_step(debug=debug)
                        creeping_ctrl.throttle = 0.8 
                        creeping_ctrl.brake = 0.0
                        print(f"[Agent] Anti-Deadlock activated.")
                        return creeping_ctrl

                    return self.emergency_stop()
            
            if intent in [RoadOption.RIGHT, RoadOption.LANEFOLLOW]:
                print(f"[TurnCheck] Scanning corner.")
                det_dist = max(self._behavior.min_proximity_threshold, self._speed_limit / 2)
                
                min_detected_d = float('inf')
                closest_obj = None

                for v in nearby_vehicles:
                    if v.id == self._vehicle.id: continue
                    
                    if is_within_distance(v.get_transform(), self._vehicle.get_transform(), det_dist, 
                                        [self._junc_scan_angle_min, self._junc_scan_angle_max], preference='right'):
                        
                        raw_d = self._vehicle.get_location().distance(v.get_location())
                        bb_d = raw_d - max(v.bounding_box.extent.y, v.bounding_box.extent.x) - max(self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
                        
                        if bb_d < min_detected_d:
                            min_detected_d = bb_d
                            closest_obj = v

                if closest_obj:
                    print(f"[TurnCheck] Blocked at {min_detected_d:.1f} m ")
                    if -1.0 < min_detected_d < 3.0:
                        print(f"[TurnCheck] Stopping.")
                        return self.emergency_stop()

            if intent in [RoadOption.LEFT, RoadOption.RIGHT]:
                junc_speed = self._junc_turn_vel
            else:
                junc_speed = min([self._behavior.max_speed, self._speed_limit - 5, self._junc_crossing_vel])
            
            self._local_planner.set_speed(junc_speed)
            return self._local_planner.run_step(debug=debug)
        
        elif (bool(current_wp.next(10.0) and any(w.is_junction for w in current_wp.next(10.0)))):
            v_target = min([self._behavior.max_speed * 0.6, (self._speed_limit - self._behavior.speed_lim_dist) * 0.6])
            self._local_planner.set_speed(v_target)
            return self._local_planner.run_step(debug=debug)
        
        # Normal behavior
        v_cruise = min([self._behavior.max_speed, self._speed_limit - self._behavior.speed_lim_dist])

        # Dynamic overtake 
        if self._is_overtaking and self._overtake_target_point is not None:
            ego_fwd = self._vehicle.get_transform().get_forward_vector()
            
            vec_to_barrier = np.array([
                self._overtake_target_point.x - ego_loc.x,
                self._overtake_target_point.y - ego_loc.y
            ])
            
            ego_vec = np.array([ego_fwd.x, ego_fwd.y])
            
            if np.dot(ego_vec, vec_to_barrier) <= 0:
                if v_cruise > self._ot_safe_reentry_vel:
                    v_cruise = self._ot_safe_reentry_vel

        self._local_planner._vehicle_controller._lat_controller.set_offset(0.0)
        self._local_planner.set_speed(v_cruise)

        return self._local_planner.run_step(debug=debug)
    
    def emergency_stop(self):
        """
        Maximum braking force application.
        """
        cmd = carla.VehicleControl()
        cmd.throttle = 0.0
        cmd.steer = self._local_planner._vehicle_controller.past_steering / 2
        cmd.brake = self._max_brake
        cmd.hand_brake = False
        return cmd