#!/usr/bin/env python3

from pathlib import Path
import cv2
import depthai as dai
import numpy as np
import time
import copy

class UnitMap:
    def __init__(self):
        self.unit_dict = {}
    
    def draw_map(self):
        if not self.unit_dict:
            return
        
        padding = 20
        min_x = min(unit.x for unit in self.unit_dict.values())
        min_y = min(unit.y for unit in self.unit_dict.values())
        max_x = max(unit.x + unit.width_px for unit in self.unit_dict.values())
        max_y = max(unit.y + unit.height_px for unit in self.unit_dict.values())
        width = int(max_x - min_x + 2 * padding)
        height = int(max_y - min_y + 2 * padding)
        drawn_map = np.zeros((height, width, 3), dtype=np.uint8)

        for id, unit in self.unit_dict.items():
            color = (id * 50 % 256, id * 80 % 256, id * 110 % 256)
            top_left = (
                int(unit.x - min_x + padding),
                int(unit.y - min_y + padding),
            )
            bottom_right = (
                int(unit.x + unit.width_px - min_x + padding),
                int(unit.y + unit.height_px - min_y + padding),
            )
            cv2.rectangle(drawn_map, top_left, bottom_right, color, 2)
            cv2.putText(
                drawn_map,
                f"ID: {id}",
                (top_left[0] + 5, top_left[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
            cv2.putText(
                drawn_map,
                f"w: {unit.width_m:.2f}mm",
                (top_left[0] + 5, top_left[1] + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
            cv2.putText(
                drawn_map,
                f"h: {unit.height_m:.2f}mm",
                (top_left[0] + 5, top_left[1] + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        cv2.imshow("Unit Map", drawn_map)
        # cv2.waitKey(0)

    def add_unit(self, id, unit):
        for existing_id, existing_unit in list(self.unit_dict.items()):#dict itsself should not be changed in lenght while iterating
            if unit.compute_iou(existing_unit) >= 0.5:
                print("deleting because: ", unit.compute_iou(existing_unit))
                del self.unit_dict[existing_id]                

        self.unit_dict[id] = unit

    def add_units_from_tracking(self, trackletsData, frame, npDepth):
        for tracklet in trackletsData:
            if (tracklet.status == dai.Tracklet.TrackingStatus.REMOVED or tracklet.status == dai.Tracklet.TrackingStatus.LOST):
                continue
            bbox = frameNorm(
                frame,
                (tracklet.roi.x, tracklet.roi.y, tracklet.roi.x + tracklet.roi.width, tracklet.roi.y + tracklet.roi.height),
            )
            width_px = bbox[2] - bbox[0]
            height_px = bbox[3] - bbox[1]
            width_m = compute_length((bbox[0], bbox[3]), (bbox[2], bbox[3]), npDepth, intrinsic_parameters)
            height_m = compute_length((bbox[0], bbox[3]), (bbox[0], bbox[1]), npDepth, intrinsic_parameters)
            current_unit_map.add_unit(tracklet.id, ScaffoldUnit(bbox[0], bbox[1], width_px, height_px, width_m, height_m))
            
    
    def remove_all_units(self):
        self.unit_dict = {}

    def compute_average_difference(self, previous_unit_map):
        x_diffs = []
        y_diffs = []
        for id, unit in self.unit_dict.items():
            if id in previous_unit_map.unit_dict:
                prev_unit = previous_unit_map.unit_dict[id]
                x_diff = unit.x - prev_unit.x
                y_diff = unit.y - prev_unit.y
                x_diffs.append(x_diff)
                y_diffs.append(y_diff)
        avg_x_diff = np.median(x_diffs) if x_diffs else 0
        avg_y_diff = np.median(y_diffs) if y_diffs else 0
        return avg_x_diff, avg_y_diff

    def update_from_unit_map(self, current_unit_map, total_x_diff, total_y_diff):
        for id, unit in current_unit_map.unit_dict.items():
            if id in self.unit_dict:
                continue # dont need it again
            left_frame_distance = unit.x
            right_frame_distance = ai_resolution[0] - (unit.x + unit.width_px)
            tolerance = 10
            if (left_frame_distance > tolerance and right_frame_distance > tolerance):
                translated_unit = ScaffoldUnit(unit.x - total_x_diff, unit.y - total_y_diff, unit.width_px, unit.height_px, unit.width_m, unit.height_m)
                self.add_unit(id, translated_unit)

class ScaffoldUnit:
    def __init__(self, x, y, width_px, height_px, width_m, height_m):
        self.x = x
        self.y = y
        self.width_px = width_px
        self.height_px = height_px
        self.width_m = width_m
        self.height_m = height_m

    def compute_iou(self, other):
        # Eigene Box
        x1_min = self.x
        y1_min = self.y
        x1_max = self.x + self.width_px
        y1_max = self.y + self.height_px
        # Andere Box
        x2_min = other.x
        y2_min = other.y
        x2_max = other.x + other.width_px
        y2_max = other.y + other.height_px
        # Schnittbereich
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        inter_w = max(0, inter_x_max - inter_x_min)
        inter_h = max(0, inter_y_max - inter_y_min)
        inter_area = inter_w * inter_h
        # Flächen
        area_self = self.width_px * self.height_px
        area_other = other.width_px * other.height_px
        union = area_self + area_other - inter_area
        if union == 0:
            return 0.0
        return inter_area / union



final_unit_map = UnitMap()
previous_unit_map = UnitMap()
current_unit_map = UnitMap()

stereo_resolution = (1280, 800)
ai_resolution = (640, 640)

def frameNorm(frame, bbox):
    normVals = np.full(len(bbox), frame.shape[0])
    normVals[::2] = frame.shape[1]
    return (np.clip(np.array(bbox), 0, 1) * normVals).astype(int)

def median_depth(npArray, point, neighbours = 7):
    h, w = npArray.shape
    point = transform_to_stereo_frame(point)
    x, y = point

    # print(f"x_min: {x - neighbours}, x_max: {x + neighbours}, y_min: {y - neighbours}, y_max: {y + neighbours}")
    
    x_min = int(max(0, x - neighbours))
    x_max = int(min(w, x + neighbours + 1))
    y_min = int(max(0, y - neighbours))
    y_max = int(min(h, y + neighbours + 1))

    region = npArray[y_min:y_max, x_min:x_max]
    non_zero = region[region != 0]
    if non_zero.size == 0:
        return 0
    return np.median(non_zero)

def compute_length(pixel1, pixel2, npArray, intrinsic_parameters):
    fx = intrinsic_parameters[0][0]
    fy = intrinsic_parameters[1][1]
    depth = median_depth(npArray, pixel1)

    dx = abs(pixel1[0] - pixel2[0]) * depth / fx
    dy = abs(pixel1[1] - pixel2[1]) * depth / fy

    if dx == 0 and dy == 0:
        return 0
    if dx != 0 and dy == 0:
        return dx
    elif dy != 0 and dx == 0:
        return dy
    else:
        print("Info: The pixels are not aligned to one axis.")
        print(f"p1: {pixel1}, p2: {pixel2}")
        return (dx**2 + dy**2)**0.5

def displayFrame(name, frame, npArray):
    blue = (255, 0, 0)
    black = (0, 0, 0)
    
    for tracklet in trackletsData:
        if (tracklet.status == dai.Tracklet.TrackingStatus.REMOVED or tracklet.status == dai.Tracklet.TrackingStatus.LOST):
            continue
        bbox = frameNorm(
            frame,
            ((tracklet.roi.x), (tracklet.roi.y), (tracklet.roi.x+tracklet.roi.width), (tracklet.roi.y+tracklet.roi.height)),
        ) 
    # for tracklet in detections:
    #     bbox = frameNorm(frame, (tracklet.xmin, tracklet.ymin, tracklet.xmax, tracklet.ymax))
                            
        
        cv2.putText(
            frame,
            labelMap[tracklet.label],
            (bbox[0] + 10, bbox[1] + 20),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.5,
            blue,
        )
        cv2.putText(
            frame,
            f"ID: {tracklet.id}",
            (bbox[0] + 10, bbox[1] + 40),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.5,
            blue,
        )
        cv2.putText(
            frame,
            f"tld{median_depth(npArray, (bbox[0], bbox[1]))}", 
            (bbox[0] + 10, bbox[1] + 60),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.5,
            black,
        )
        cv2.putText(
            #logic for displaying length of bounding box 
            frame,
            f"Length: {compute_length((bbox[0], bbox[1]), (bbox[2], bbox[1]), npArray, intrinsic_parameters)}mm",
            (bbox[0] + 10, bbox[1] + 80),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.5,
            black,
        )
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), blue, 2)

    # Show the frame
    cv2.imshow(name, frame)

def transform_to_stereo_frame(pixel):
    
    pixel_x = pixel[0] + (stereo_resolution[0]//2 - ai_resolution[0]//2)
    pixel_y = pixel[1] + (stereo_resolution[1]//2 - ai_resolution[1]//2)
    return (pixel_x, pixel_y)


intrinsic_parameters = None

with dai.Device() as device:
    calibData = device.readCalibration()
    intrinsic_parameters = calibData.getCameraIntrinsics(dai.CameraBoardSocket.CAM_B)

# Create pipeline
with dai.Pipeline() as pipeline:
    if(1):
        #stereo
        monoLeft = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        monoRight = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        stereo = pipeline.create(dai.node.StereoDepth)

        monoLeftOut = monoLeft.requestFullResolutionOutput()
        monoRightOut = monoRight.requestFullResolutionOutput()
        monoLeftOut.link(stereo.left)
        monoRightOut.link(stereo.right)

        stereo.setRectification(True)
        stereo.setExtendedDisparity(True)
        stereo.setLeftRightCheck(True)

        disparityQueue = stereo.disparity.createOutputQueue()
        depthQueue = stereo.depth.createOutputQueue()

        #ai vision
        cameraNode = pipeline.create(dai.node.Camera).build()
        nn_archive = dai.NNArchive("C:\\Users\\AndreasGeisler\\Desktop\\oakctl_test\\my-examples\\scaffold_object_detection2\\yolo11_640x640.rvc2.tar.xz")
        detectionNetwork = pipeline.create(dai.node.DetectionNetwork).build(cameraNode, nn_archive)
        detectionNetwork.setConfidenceThreshold(0.9)
        labelMap = detectionNetwork.getClasses()

        #object tracking
        objectTracker = pipeline.create(dai.node.ObjectTracker)
        objectTracker.setTrackerType(dai.TrackerType.ZERO_TERM_IMAGELESS)
        objectTracker.setTrackerIdAssignmentPolicy(dai.TrackerIdAssignmentPolicy.UNIQUE_ID)
        preview = objectTracker.passthroughTrackerFrame.createOutputQueue()
        tracklets = objectTracker.out.createOutputQueue()
        detectionNetwork.passthrough.link(objectTracker.inputTrackerFrame)
        detectionNetwork.passthrough.link(objectTracker.inputDetectionFrame)
        detectionNetwork.out.link(objectTracker.inputDetections)

        qRgb = detectionNetwork.passthrough.createOutputQueue()
        qDet = detectionNetwork.out.createOutputQueue()

        pipeline.start()

        frame = None
        detections = []
        startTime = time.monotonic()
        counter = 0
        n_frames_with_detections = 0

        maxDisparity = 1
        colorMap = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_JET)
        colorMap[0] = [0, 0, 0]  # to make zero-disparity pixels black

        trackletsData = []
        total_x_diff, total_y_diff = 0, 0

    while pipeline.isRunning():
        disparity = disparityQueue.get()
        depth = depthQueue.get()
        assert isinstance(disparity, dai.ImgFrame)
        assert isinstance(depth, dai.ImgFrame)
        npDisparity = disparity.getFrame()
        npDepth = depth.getFrame()
        maxDisparity = max(maxDisparity, np.max(npDisparity))
        colorizedDisparity = cv2.applyColorMap(((npDisparity / maxDisparity) * 255).astype(np.uint8), colorMap)

        inRgb: dai.ImgFrame = qRgb.get()
        inDet: dai.ImgDetections = qDet.get()

        track=tracklets.get()
        assert isinstance(track, dai.Tracklets), "Expected Tracklets"

        if inRgb is not None:
            frame = inRgb.getCvFrame()
            cv2.putText(
                frame,
                "NN fps: {:.2f}".format(counter / (time.monotonic() - startTime)),
                (2, frame.shape[0] - 4),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.4,
                (0, 0, 0),
            )

        if inDet is not None and trackletsData is not None:
            detections = inDet.detections
            trackletsData = track.tracklets
            counter += 1
            if len(detections) > 3:
                n_frames_with_detections += 1
            
        if frame is None and n_frames_with_detections>0:
            print("warning, frame is none again")

        
        if frame is not None:
            displayFrame("rgb", frame, npDepth)
            final_unit_map.draw_map()
            #abfragen ob es der erste frame ist
            if(n_frames_with_detections == 1):
                current_unit_map.add_units_from_tracking(trackletsData, frame, npDepth)
                final_unit_map = copy.deepcopy(current_unit_map)
                previous_unit_map = copy.deepcopy(current_unit_map)
                current_unit_map.remove_all_units()
            else:
                current_unit_map.add_units_from_tracking(trackletsData, frame, npDepth)
                avg_x_diff, avg_y_diff = current_unit_map.compute_average_difference(previous_unit_map)
                print(f"Average x difference: {avg_x_diff}, Average y difference: {avg_y_diff}")
                total_x_diff += avg_x_diff
                total_y_diff += avg_y_diff
                final_unit_map.update_from_unit_map(current_unit_map, total_x_diff, total_y_diff)


                previous_unit_map = copy.deepcopy(current_unit_map)
                current_unit_map.remove_all_units()

        if cv2.waitKey(1) == ord("q"):
            pipeline.stop()
            final_unit_map.draw_map()
            break
