"""Only run in an isolated ROS graph: ROS_DOMAIN_ID=87, network disabled."""
import json
import math
import os
import unittest


@unittest.skipUnless(os.environ.get('ROS_DOMAIN_ID')=='87', 'isolated ROS domain required')
class OpeningGraph(unittest.TestCase):
    def test_alignment_mode_never_arms_or_locks(self):
        import rclpy
        from sensor_msgs.msg import LaserScan
        from field_obstacle.detector_node import ObstacleDetectorNode
        rclpy.init(args=['--ros-args','-p','live_preview:=true'])
        self.addCleanup(rclpy.shutdown)
        detector=ObstacleDetectorNode()
        self.addCleanup(detector.destroy_node)
        scan=LaserScan(angle_min=0.,angle_increment=math.pi/200,ranges=[3.6]*400)
        for k in range(16):
            scan.header.stamp.sec=200+k//10
            scan.header.stamp.nanosec=(k%10)*100000000
            detector.on_scan(scan)
        self.assertIsNone(detector.snapshot)
        self.assertEqual(detector.count_subscribers('/scan'),1)

    def test_scan_once_then_ignore_late_empty_scans(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import String
        from field_obstacle.sim_scan import simulate_scan
        from field_obstacle.detector_node import ObstacleDetectorNode
        from field_obstacle.mission_node import MissionNode
        rclpy.init(args=[])
        self.addCleanup(rclpy.shutdown)
        detector,mission = ObstacleDetectorNode(),MissionNode()
        ex=SingleThreadedExecutor()
        for node in (detector,mission):
            self.addCleanup(node.destroy_node)
            ex.add_node(node)
        self.addCleanup(ex.shutdown)
        def send(k,obstacles):
            r,start,inc=simulate_scan(2.25,2.25,math.radians(-86),obstacles)
            scan=LaserScan()
            scan.header.frame_id='laser_link'
            scan.header.stamp.sec=100+k//10
            scan.header.stamp.nanosec=(k%10)*100000000
            scan.angle_min=start
            scan.angle_increment=inc
            scan.ranges=r
            detector.on_scan(scan)
            for _ in range(4):
                ex.spin_once(timeout_sec=.005)
        obs=[(1.62,1.2,.04)]
        for k in range(7): send(k,[])
        for k in range(10): send(20+k,obs)
        send(29,obs)
        self.assertIsNone(mission.seg,'partial or repeated scans must not start a mission')
        send(30,obs)
        send(31,obs)
        for _ in range(80):
            ex.spin_once(timeout_sec=.02)
            if mission.seg: break
        self.assertEqual(mission.seg['S56']['status'],'blocked')
        self.assertEqual(mission.state,'IDLE')
        for k in range(32,53): send(k,[])
        self.assertEqual(mission.seg['S56']['status'],'blocked')
        self.assertEqual(detector.count_subscribers('/scan'),0)
        mission.start_mission()
        self.assertEqual(mission.state,'RUNNING')
        self.assertEqual(mission.leg['node_chain'],[9,6])
        mission.on_cmd(String(data='reset'))
        mission.on_network(String(data=json.dumps({'locked':False,'segments':{},'nodes':{}})))
        self.assertEqual(mission.seg['S56']['status'],'blocked')

    def test_unreachable_later_station_prevents_dispatch(self):
        import rclpy
        from std_msgs.msg import String
        from field_obstacle.mission_node import MissionNode
        rclpy.init(args=[])
        self.addCleanup(rclpy.shutdown)
        node=MissionNode()
        self.addCleanup(node.destroy_node)
        obs=[dict(id=1,x_min=1.16,x_max=1.24,y_min=1.98,y_max=2.06)]
        seg,nodes=node.core.evaluate_network(obs)
        node.on_network(String(data=json.dumps(dict(locked=True,frames=12,stamp_ns=10,start_zone=1,
                                                      obstacles=obs,segments=seg,nodes=nodes))))
        node.start_mission()
        self.assertEqual(node.state,'FAILED')
        self.assertIsNone(node.path_stamp)
