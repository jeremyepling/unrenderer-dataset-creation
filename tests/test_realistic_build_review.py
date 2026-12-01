import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from calibration.world import create_world
from training.decorative_labels import NEAR_PLANE, Geometry, Quad, clip_near_plane, externally_facing
from training.realistic_build_review import pose_from_camera, verify_native


class ReviewCaptureTests(unittest.TestCase):
    def test_near_plane_keeps_a_face_that_crosses_the_camera(self):
        projected = np.array([[-1., -1., -.1], [1., -1., .1],
                              [1., 1., .3], [-1., 1., .1]])
        polygon = clip_near_plane(projected)
        self.assertEqual(polygon.shape, (5, 3))
        np.testing.assert_allclose(polygon[[0, 1], 2], NEAR_PLANE)
        np.testing.assert_array_equal(polygon[2:], projected[1:])

    def test_visible_quad_obeys_native_model_offset_and_face_skip(self):
        point = (0, 67, 0)
        corners = np.array(((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)))
        quad = Quad(corners, np.array([0, 0, 1]), 'south', (0, 0, 1))
        geometry = {point: Geometry('model', (quad,))}
        rows = {point: {'model_offset': (0.25, 0, 0), 'skipped_faces': []}}
        eye = np.array([0, 68, 3])
        _, _, shifted = next(externally_facing(geometry, eye, rows))
        np.testing.assert_array_equal(shifted, corners + point + (0.25, 0, 0))
        rows[point]['skipped_faces'].append('south')
        self.assertEqual(list(externally_facing(geometry, eye, rows)), [])

    def test_flat_world_surface_and_spawn_follow_requested_ground(self):
        meta = dict(world_version=1, id='fixture', stable=True)
        for options, ground in (({}, 64), ({'ground': 66}, 66)):
            with self.subTest(ground=ground), patch('calibration.world.save_nbt') as save:
                create_world(Path('unused'), meta, **options)
                data = {call.args[0].name: call.args[1] for call in save.call_args_list}
                generator = data['world_gen_settings.dat']['data']['dimensions']['minecraft:overworld']['generator']
                layers = generator['settings']['layers']
                self.assertEqual(-64 + sum(layer['height'] for layer in layers) - 1, ground)
                self.assertEqual(data['level.dat']['Data']['spawn']['pos'][1][1], ground + 1)

    def test_camera_target_preserves_eye_offset_and_heading(self):
        camera = dict(x=3, feetY=1, z=5, yaw=180, pitch=0, fov=55)
        pose = pose_from_camera(camera, (384, 145, 16))
        self.assertAlmostEqual(pose['target'][0], 387)
        self.assertAlmostEqual(pose['target'][1], 147.62)
        self.assertAlmostEqual(pose['target'][2], 11)

    def test_native_validation_rejects_missing_blocks_and_wrong_camera(self):
        view = dict(id='test', clock_ticks=400, **pose_from_camera(
            dict(x=3, feetY=1, z=5, yaw=180, pitch=0, fov=55), (0, 0, 0)))
        pose = dict(id='test', minecraft_version='26.3', clock_ticks=400, image_size=[1440, 900],
                    hud_hidden=True, resource_packs=['vanilla'], raining=False, thundering=False,
                    neighbor_shapes_reconciled=True, terrain_filtering='none', eye_world=[3, 2.62, 5],
                    yaw_pitch_deg=[180, 0], vertical_fov_deg=55)
        row = dict(x=0, y=0, z=0, block_id='stone', state='Block{minecraft:stone}')
        expected = {(0, 0, 0): dict(block_id='stone', expected='minecraft:stone')}
        self.assertEqual(verify_native(view, pose, [row], expected)['block_count'], 1)
        with self.assertRaisesRegex(ValueError, 'missing'):
            verify_native(view, pose, [], expected)
        with self.assertRaisesRegex(ValueError, 'rotation'):
            verify_native(view, dict(pose, yaw_pitch_deg=[0, 0]), [row], expected)
        with self.assertRaisesRegex(ValueError, 'disappeared'):
            verify_native(view, pose, [dict(row, block_id='air')], expected)


if __name__ == '__main__':
    unittest.main()
