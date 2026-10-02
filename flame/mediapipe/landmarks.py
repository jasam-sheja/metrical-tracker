# -*- coding: utf-8 -*-

# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# You can only use this computer program if you have closed
# a license agreement with MPG or you get the right to use the computer
# program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and
# liable to prosecution.
#
# Copyright©2023 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems. All rights reserved.
#
# Contact: mica@tue.mpg.de

import numpy as np

# Static face-mesh connection constants, copied verbatim from
# mediapipe.python.solutions.face_mesh_connections: frozensets of (start, end)
# node-index pairs over the 478-pt MediaPipe face mesh. Inlined (2026-09) so
# the tracker no longer imports mediapipe — and with it the TensorFlow
# runtime — just for these constants; no MediaPipe inference runs in the
# tracking path (the 478-pt landmarks arrive as a precomputed .bl2).
# fmt: off
FACEMESH_FACE_OVAL = frozenset([(10, 338), (21, 54), (54, 103), (58, 132), (67, 109), (93, 234), (103, 67), (109, 10), (127, 162), (132, 93), (136, 172), (148, 176), (149, 150), (150, 136), (152, 148), (162, 21), (172, 58), (176, 149), (234, 127), (251, 389), (284, 251), (288, 397), (297, 332), (323, 361), (332, 284), (338, 297), (356, 454), (361, 288), (365, 379), (377, 152), (378, 400), (379, 378), (389, 356), (397, 365), (400, 377), (454, 323)])
FACEMESH_LEFT_EYEBROW = frozenset([(276, 283), (282, 295), (283, 282), (293, 334), (295, 285), (296, 336), (300, 293), (334, 296)])
FACEMESH_RIGHT_EYEBROW = frozenset([(46, 53), (52, 65), (53, 52), (63, 105), (65, 55), (66, 107), (70, 63), (105, 66)])
FACEMESH_LEFT_EYE = frozenset([(249, 390), (263, 249), (263, 466), (373, 374), (374, 380), (380, 381), (381, 382), (382, 362), (384, 398), (385, 384), (386, 385), (387, 386), (388, 387), (390, 373), (398, 362), (466, 388)])
FACEMESH_RIGHT_EYE = frozenset([(7, 163), (33, 7), (33, 246), (144, 145), (145, 153), (153, 154), (154, 155), (155, 133), (157, 173), (158, 157), (159, 158), (160, 159), (161, 160), (163, 144), (173, 133), (246, 161)])
FACEMESH_LEFT_IRIS = frozenset([(474, 475), (475, 476), (476, 477), (477, 474)])
FACEMESH_RIGHT_IRIS = frozenset([(469, 470), (470, 471), (471, 472), (472, 469)])
FACEMESH_LIPS = frozenset([(0, 267), (13, 312), (14, 317), (17, 314), (37, 0), (39, 37), (40, 39), (61, 146), (61, 185), (78, 95), (78, 191), (80, 81), (81, 82), (82, 13), (84, 17), (87, 14), (88, 178), (91, 181), (95, 88), (146, 91), (178, 87), (181, 84), (185, 40), (191, 80), (267, 269), (269, 270), (270, 409), (310, 415), (311, 310), (312, 311), (314, 405), (317, 402), (318, 324), (321, 375), (324, 308), (375, 291), (402, 318), (405, 321), (409, 291), (415, 308)])
# fmt: on
def keypoints_to_array(keypoint_list):
    return np.unique(np.hstack(([np.array(kp_ids) for kp_ids in keypoint_list])))


def merge_keypoint_ids(keypoint_lists):
    return np.hstack([keypoints_to_array(keypoint_list) for keypoint_list in keypoint_lists])


CONTOUR_LANDMARK_IDS = keypoints_to_array(FACEMESH_FACE_OVAL)
LEFT_EYEBROW_LANDMARK_IDS = keypoints_to_array(FACEMESH_LEFT_EYEBROW)
RIGHT_EYEBROW_LANDMARK_IDS = keypoints_to_array(FACEMESH_RIGHT_EYEBROW)
LEFT_EYE_LANDMARK_IDS = keypoints_to_array(FACEMESH_LEFT_EYE)
RIGHT_EYE_LANDMARK_IDS = keypoints_to_array(FACEMESH_RIGHT_EYE)
NOSE_LANDMARK_IDS = np.array([168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358])
LIPS_LANDMARK_IDS = keypoints_to_array(FACEMESH_LIPS)
MP_LANDMARKS = np.hstack((LEFT_EYEBROW_LANDMARK_IDS, RIGHT_EYEBROW_LANDMARK_IDS, LEFT_EYE_LANDMARK_IDS, RIGHT_EYE_LANDMARK_IDS, NOSE_LANDMARK_IDS, LIPS_LANDMARK_IDS))

LEFT_IRIS_LANDMARK_IDS = keypoints_to_array(FACEMESH_LEFT_IRIS)
RIGHT_IRIS_LANDMARK_IDS = keypoints_to_array(FACEMESH_RIGHT_IRIS)


# MP_LANDMARKS = np.hstack((LEFT_EYEBROW_LANDMARK_IDS, RIGHT_EYEBROW_LANDMARK_IDS, LEFT_EYE_LANDMARK_IDS, RIGHT_EYE_LANDMARK_IDS, NOSE_LANDMARK_IDS, LIPS_LANDMARK_IDS, LEFT_IRIS_LANDMARK_IDS, RIGHT_IRIS_LANDMARK_IDS))


def get_idx(index):
    index = np.asarray(index)
    return np.flatnonzero(np.isin(MP_LANDMARKS, index)).tolist()
