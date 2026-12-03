# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

""" This module contains the different parameters sets for each behavior. """


class Cautious(object):
    """Class for Cautious agent."""
    max_speed = 30
    speed_lim_dist = 6
    speed_decrease = 12
    safety_time = 4.0              
    min_proximity_threshold = 20    
    braking_distance = 15           
    tailgate_counter = 0


class Normal(object):
    """Class for Normal agent."""
    max_speed = 50
    speed_lim_dist = 3
    speed_decrease = 15             
    safety_time = 2                 
    min_proximity_threshold = 10  
    braking_distance = 5           
    tailgate_counter = 0


class Aggressive(object):
    """Class for Aggressive agent."""
    max_speed = 80
    speed_lim_dist = 1
    speed_decrease = 8
    safety_time = 3
    min_proximity_threshold = 15
    braking_distance = 3           
    tailgate_counter = -1