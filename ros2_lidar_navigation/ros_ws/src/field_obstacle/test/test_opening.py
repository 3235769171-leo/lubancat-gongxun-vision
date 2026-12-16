"""Competition regressions. Run from the package directory with unittest or pytest."""
import math
from pathlib import Path
import unittest
import yaml

from field_obstacle.core import FieldObstacleCore, SEGMENTS
from field_obstacle.mission import MissionPlanner
from field_obstacle.sim_scan import simulate_scan
from field_obstacle.tracker import HolonomicTracker


def box(x, y, i=1):
    return dict(id=i, x_min=x-.04, x_max=x+.04, y_min=y-.04, y_max=y+.04)


class Competition(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((Path(__file__).resolve().parents[1]/'config/field.yaml').read_text(encoding='utf8'))
        self.core = FieldObstacleCore(self.cfg)
        self.planner = MissionPlanner(self.cfg)

    def mission(self, zone, obstacles=()):
        return self.planner.plan_sequence(self.core, zone, *self.core.evaluate_network(list(obstacles)))

    def test_both_empty_runs_follow_cal16(self):
        for zone,home,sy,ey,yaw in [(2,3,.15,.3,90), (1,9,2.25,2.1,-90)]:
            legs = self.mission(zone)
            self.assertEqual([l['node_chain'] for l in legs],[[home,6],[6,5,8],[8,5,2],[2,1,4],[4,5,8],[8,5,2],[2,1,4],[4,5,6,home]])
            self.assertEqual(legs[0]['waypoints'], [[2.25,sy],[2.1,ey],[2.1,1.2]])
            self.assertEqual(legs[2]['waypoints'], [[1.2,2.02],[1.2,.4],[1.2,.35]])
            self.assertEqual(legs[3]['waypoints'], [[1.2,.35],[.35,.35],[.35,1.2]])
            self.assertEqual(legs[-1]['waypoints'], [[.35,1.2],[2.1,1.2],[2.1,ey],[2.25,sy]])
            self.assertEqual([l['yaw_deg'] for l in legs], [yaw,180,0,-90,180,0,-90,yaw])
            self.assertEqual(sum(len(l['waypoints'])-1 for l in legs),17)

    def test_no_entry_to_blocked_start_or_goal(self):
        seg, nodes = self.core.evaluate_network([box(2.125,1.2)])
        for a,b in [(9,6),(6,3),(6,6)]:
            rt = self.core.plan_route(a,b,seg,nodes)
            self.assertFalse(rt['reachable'])
            self.assertFalse(rt['waypoints'])
        self.assertEqual(len(self.mission(1,[box(2.125,1.2)])),1)

    def test_opening_rejects_partial_empty_and_stale_scans(self):
        from field_obstacle.opening import valid_frame, validate_record
        frame = dict(ns=5000000000, start=0., step=math.pi/200, ranges=[1.0]*400)
        self.assertTrue(valid_frame(frame))
        self.assertFalse(valid_frame(dict(frame, ranges=[0]*400)))
        self.assertFalse(valid_frame(dict(frame, ranges=[1.]*180)))
        record = dict(zone=1, frames=[dict(frame,ns=frame['ns']+i*100000000) for i in range(12)])
        validate_record(record,1,12)
        for bad,z in [(record,2),(dict(record,frames=[frame]*12),1),(dict(record,frames=[frame]),1)]:
            with self.assertRaises(ValueError):
                validate_record(bad,z,12)

    def test_edge_of_station_can_block_docking_even_when_junction_is_open(self):
        legs = self.mission(1,[box(1.2,1.9)])
        self.assertEqual(len(legs),2)
        self.assertFalse(legs[-1]['reachable'])
        self.assertFalse(legs[-1]['waypoints'])

    def test_detour_no_reverse_at_docks_and_keep_rough_approach(self):
        for zone in (1,2):
            legs = self.mission(zone,[box(.44,.77)])
            for i in (3,6):
                self.assertEqual(legs[i]['node_chain'], [2,5,4])
                self.assertEqual(legs[i]['waypoints'], [[1.2,.35],[1.2,1.2],[.35,1.2]])
            for leg in self.mission(zone,[box(1.2,1.63)]):
                if leg["target"]=="粗加工区" and leg["reachable"]:
                    self.assertEqual(leg["waypoints"][-2:],[[1.2,.4],[1.2,.35]])

    def test_detour_rejoins_only_affected_leg(self):
        for zone in (1,2):
            legs=self.mission(zone,[box(1.62,1.2)])
            self.assertEqual(legs[1]['node_chain'],[6,9,8])
            self.assertEqual(legs[1]['waypoints'][-1],[1.2,2.02])
            self.assertEqual(legs[3]['node_chain'],[2,1,4])
            self.assertNotIn([5,6], [l['node_chain'][i:i+2] for l in legs for i in range(len(l['node_chain']))])

    def test_crossing_obstacle_disallows_clipping_and_shortcuts(self):
        self.core.evaluate_network([box(1.62,1.20)])
        self.assertFalse(self.core.path_clear([(1.2,1.2),(2.1,1.2)]))
        self.assertFalse(self.core.path_clear([(.35,1.2),(1.2,2.02)]))
        self.assertFalse(self.core.path_clear([(1.2,.13),(1.2,.5)]))
        self.assertTrue(self.core.path_clear([(.35,1.2),(1.2,1.2),(1.2,2.02)]))

    def test_sim_scan_all_roads_drive_two_batches(self):
        for zone in (1,2):
            h=self.planner.start_zones[zone]
            for road in SEGMENTS:
                a,b,c,d=road['bounds']
                ox,oy=(a+b)/2,(c+d)/2
                sensor=(h['x'],h['y'],math.radians(h['yaw_deg']+4))
                scans=simulate_scan(*sensor,[(ox,oy,.04)])
                core=FieldObstacleCore(self.cfg)
                for _ in range(12):
                    pts,_=core.transform_and_filter(*scans,*sensor)
                    cells=core.update_grid(pts)
                obs=core.cluster_obstacles(cells,*sensor[:2])
                seg,nodes=core.evaluate_network(obs)
                self.assertEqual(seg[road['id']]['status'],'blocked',(zone,road['id']))
                legs=self.planner.plan_sequence(core,zone,seg,nodes)
                self.assertEqual(len(legs),8)
                x,y,yaw=h['x'],h['y'],math.radians(h['yaw_deg'])
                tracker=HolonomicTracker(**self.cfg['tracker'])
                for leg in legs:
                    self.assertTrue(leg['reachable'],(zone,road['id'],leg))
                    self.assertTrue(core.path_clear(leg['waypoints']))
                    tracker.set_path(leg['waypoints'],math.radians(leg['yaw_deg']))
                    for _ in range(2000):
                        vx,vy,w,done=tracker.step(x,y,yaw,.02)
                        if done: break
                        x+=(vx*math.cos(yaw)-vy*math.sin(yaw))*.02
                        y+=(vx*math.sin(yaw)+vy*math.cos(yaw))*.02
                        yaw+=w*.02
                        self.assertGreater(math.hypot(x-ox,y-oy),.19)
                        for left in (.55,1.4):
                            for bottom in (.55,1.4):
                                self.assertFalse(left-.15<x<left+.60 and bottom-.15<y<bottom+.60,(zone,road['id'],leg,x,y))
                    self.assertTrue(done,leg)
                self.assertLess(math.hypot(x-2.25,y-(2.25 if zone==1 else .15)),.011)
