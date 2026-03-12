#!/usr/bin/env python3

from pathlib import Path
import cv2
import depthai as dai
import numpy as np
import time
import copy
from dataclasses import dataclass
from sklearn.cluster import KMeans


def center_point(tracklet):
    return (tracklet.roi.x + tracklet.roi.width/2, tracklet.roi.y + tracklet.roi.height/2)

class UnitMap:
    def __init__(self):
        self.unit_dict = {}
    
    def draw_map(self, window_name):
        if not self.unit_dict:
            return

        cell_size = 60
        padding = 40

        # Grid-Grenzen bestimmen
        min_grid_x = min(grid_pos[0] for grid_pos in self.unit_dict.keys())
        min_grid_y = min(grid_pos[1] for grid_pos in self.unit_dict.keys())
        max_grid_x = max(grid_pos[0] for grid_pos in self.unit_dict.keys())
        max_grid_y = max(grid_pos[1] for grid_pos in self.unit_dict.keys())

        grid_width = max_grid_x - min_grid_x + 1
        grid_height = max_grid_y - min_grid_y + 1

        width = grid_width * cell_size + 2 * padding
        height = grid_height * cell_size + 2 * padding

        drawn_map = np.zeros((height, width, 3), dtype=np.uint8)

        for (grid_x, grid_y), unit in self.unit_dict.items():

            # Position relativ zum kleinsten Grid-Wert
            draw_x = (grid_x - min_grid_x) * cell_size + padding
            draw_y = (grid_y - min_grid_y) * cell_size + padding

            top_left = (draw_x, draw_y)
            bottom_right = (draw_x + cell_size, draw_y + cell_size)

            color = (
                unit.id * 50 % 256,
                unit.id * 80 % 256,
                unit.id * 110 % 256,
            )

            cv2.rectangle(drawn_map, top_left, bottom_right, color, 2)

            cv2.putText(
                drawn_map,
                f"ID: {unit.id}",
                (draw_x + 5, draw_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )

            cv2.putText(
                drawn_map,
                f"W: {unit.width_m:.1f}mm",
                (draw_x + 5, draw_y + 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

            cv2.putText(
                drawn_map,
                f"H: {unit.height_m:.1f}mm",
                (draw_x + 5, draw_y + 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

        cv2.imshow(window_name, drawn_map)
        # cv2.waitKey(0)

    def add_unit(self, grid_pos, unit):
        # for existing_grid_pos, existing_unit in list(self.unit_dict.items()):#dict itsself should not be changed in lenght while iterating
        #     if unit.compute_iou(existing_unit) >= 0.5:
        #         print("deleting because: ", unit.compute_iou(existing_unit))
        #         del self.unit_dict[existing_grid_pos]                

        self.unit_dict[grid_pos] = unit


    def add_units_from_tracking1(self, trackletsData, frame, npDepth):
        first_tracklet = None
        if (trackletsData is None):
            return
        widths = [tracklet.roi.width for tracklet in trackletsData]
        heights = [tracklet.roi.height for tracklet in trackletsData]
        if widths and heights and not any(np.isnan(widths)) and not any(np.isnan(heights)):
            avg_width = np.mean(widths)
            avg_height = np.mean(heights)
        else:
            avg_width = 0  # or some default value
            avg_height = 0

        for tracklet in trackletsData:
        
            if (tracklet.status == dai.Tracklet.TrackingStatus.REMOVED or tracklet.status == dai.Tracklet.TrackingStatus.LOST):
                continue

            valid_tracklets = [
                t for t in trackletsData
                if t.status not in (
                    dai.Tracklet.TrackingStatus.REMOVED,
                    dai.Tracklet.TrackingStatus.LOST
                )
            ]
            if not valid_tracklets:
                return
            
            bbox = frameNorm(
                frame,
                (tracklet.roi.x, tracklet.roi.y, tracklet.roi.x + tracklet.roi.width, tracklet.roi.y + tracklet.roi.height),
            )
            width_px = bbox[2] - bbox[0]
            height_px = bbox[3] - bbox[1]
            width_m = compute_length((bbox[0], bbox[3]), (bbox[2], bbox[3]), npDepth, intrinsic_parameters)
            height_m = compute_length((bbox[0], bbox[3]), (bbox[0], bbox[1]), npDepth, intrinsic_parameters)
            if(first_tracklet is None):
                self.add_unit((0, 0), ScaffoldUnit(tracklet.id, bbox[0], bbox[1], width_px, height_px, width_m, height_m))
                first_tracklet = tracklet
            else:
                center_distance = [
                    center_point(tracklet)[0] - center_point(first_tracklet)[0],
                    center_point(tracklet)[1] - center_point(first_tracklet)[1]
                ]
                border_distance = [
                    center_distance[0] - first_tracklet.roi.width/2 - tracklet.roi.width/2,
                    center_distance[1] - first_tracklet.roi.height/2 - tracklet.roi.height/2
                ]
                grid_distance = [
                    int(round(border_distance[0]/avg_width, 0)),
                    int(round(border_distance[1]/avg_height, 0)) 
                ]
                self.add_unit((grid_distance[0], grid_distance[1]), ScaffoldUnit(tracklet.id, bbox[0], bbox[1], width_px, height_px, width_m, height_m))
    
    def add_units_from_tracking(self, trackletsData, frame, npDepth):
        if trackletsData is None or len(trackletsData) == 0:
            return

        # Filter valide Tracklets
        valid_tracklets = [
            t for t in trackletsData
            if t.status not in (
                dai.Tracklet.TrackingStatus.REMOVED,
                dai.Tracklet.TrackingStatus.LOST
            )
        ]
        if not valid_tracklets:
            return

        # Mittelpunkte der Tracklets
        centers = np.array([
            [
                tracklet.roi.x + tracklet.roi.width / 2,
                tracklet.roi.y + tracklet.roi.height / 2
            ] 
            for tracklet in valid_tracklets
        ])

        #determine k
        x_sorted = np.sort(centers[:, 0])
        y_sorted = np.sort(centers[:, 1])

        differences_x = np.diff(x_sorted)
        differences_y = np.diff(y_sorted)
        print(differences_x)

        big_differences_x = np.where(differences_x > np.nanmean(differences_x))[0] if differences_x.size > 0 else np.array([], dtype=int)
        big_differences_y = np.where(differences_y > np.nanmean(differences_y))[0] if differences_y.size > 0 else np.array([], dtype=int)
        
        k_x = max(1, len(big_differences_x)+1)
        k_y = max(1, len(big_differences_y)+1)

        k_x = min(k_x, len(valid_tracklets))
        k_y= min(k_y, len(valid_tracklets))


        # K-Means Clustering in x- und y-Richtung
        kmeans_x = KMeans(n_clusters=k_x, n_init=10, random_state=42).fit(centers[:, 0].reshape(-1, 1))
        kmeans_y = KMeans(n_clusters=k_y, n_init=10, random_state=42).fit(centers[:, 1].reshape(-1, 1))
        #print(k_x, k_y)

        order_x = np.argsort(kmeans_x.cluster_centers_.flatten())
        map_x = {old: new for new, old in enumerate(order_x)}
        labels_x = np.array([map_x[l] for l in kmeans_x.labels_])
        order_y = np.argsort(kmeans_y.cluster_centers_.flatten())
        map_y = {old: new for new, old in enumerate(order_y)}
        labels_y = np.array([map_y[l] for l in kmeans_y.labels_])

        # Cluster-Labels als Gitterkoordinaten
        grid_coords = list(zip(labels_x, labels_y))
        # Berechne mittlere Breite und Höhe in Pixeln
        # avg_width = np.mean([tracklet.roi.width for tracklet in valid_tracklets])
        # avg_height = np.mean([tracklet.roi.height for tracklet in valid_tracklets])

        # Füge Tracklets mit K-Means Gitter-Keys hinzu
        for tracklet, (i, j) in zip(valid_tracklets, grid_coords):
            bbox = frameNorm(
                frame,
                (tracklet.roi.x, tracklet.roi.y, tracklet.roi.x + tracklet.roi.width, tracklet.roi.y + tracklet.roi.height),
            )
            width_px = bbox[2] - bbox[0]
            height_px = bbox[3] - bbox[1]
            width_m = compute_length((bbox[0], bbox[3]), (bbox[2], bbox[3]), npDepth, intrinsic_parameters)
            height_m = compute_length((bbox[0], bbox[3]), (bbox[0], bbox[1]), npDepth, intrinsic_parameters)

            self.add_unit(
                (i, j),
                ScaffoldUnit(tracklet.id, bbox[0], bbox[1], width_px, height_px, width_m, height_m)
            )

        self.draw_map("current")

        # Grid einzeichnen
        # frame_with_grid = self.draw_grid_on_frame(
        #     frame,
        #     kmeans_x.cluster_centers_.flatten(),
        #     kmeans_y.cluster_centers_.flatten()
        # )

        # # Optional: anzeigen
        # cv2.imshow("Frame with Grid", frame_with_grid)
        # cv2.waitKey(1)

    def draw_grid_on_frame(self, frame, x_centers, y_centers, color=(0,255,0), thickness=1):
        x_lines = sorted([int(x*320) for x in x_centers])
        y_lines = sorted([int(y*320) for y in y_centers])
        for x in x_lines:
            cv2.line(frame, (x,0), (x,frame.shape[0]), color, thickness)
        for y in y_lines:
            cv2.line(frame, (0,y), (frame.shape[1],y), color, thickness)
        return frame

    def remove_all_units(self):
        self.unit_dict = {}

    def update_from_unit_map(self, current_unit_map):
        existing_ids = {final_unit.id: final_grid_distance for final_grid_distance, final_unit in self.unit_dict.items()}
        grid_distance_offsets = []
        for current_grid_distance, current_unit in current_unit_map.unit_dict.items():
            if current_unit.id in existing_ids:
                grid_distance_offsets.append((
                    existing_ids[current_unit.id][0] - current_grid_distance[0],
                    existing_ids[current_unit.id][1] - current_grid_distance[1]
                ))
        # avg_grid_distance_offset = [
        #     np.mean([offset[0] for offset in grid_distance_offsets]),
        #     np.mean([offset[1] for offset in grid_distance_offsets])
        # ]
        from collections import Counter
        if grid_distance_offsets:
            most_common_grid_distance_offset = [
                Counter(offset[0] for offset in grid_distance_offsets).most_common(1)[0][0],
                Counter(offset[1] for offset in grid_distance_offsets).most_common(1)[0][0]
            ]
        else:
            most_common_grid_distance_offset = [0, 0]  # oder ein anderes Default
            
        #TODO if 2 different offset occure with the same amount of fitting ids the newer offset should be chosen

        #delete the entries in final unit map where the grid distance is contradictory
        for current_grid_distance, current_unit in current_unit_map.unit_dict.items():
            if current_unit.id in existing_ids:
                grid_distance_offset = [
                    existing_ids[current_unit.id][0] - current_grid_distance[0],
                    existing_ids[current_unit.id][1] - current_grid_distance[1]
                ]
                if grid_distance_offset != most_common_grid_distance_offset:
                    del self.unit_dict[existing_ids[current_unit.id]]

        

        # if (avg_grid_distance_offset[0] != round(avg_grid_distance_offset[0],0)): print("Warning: unregular x offset")
        # if (avg_grid_distance_offset[1] != round(avg_grid_distance_offset[1],0)): print("Warning: unregular y offset")
        # print(avg_grid_distance_offset[0], avg_grid_distance_offset[1])

        existing_ids = {final_unit.id: final_grid_distance for final_grid_distance, final_unit in self.unit_dict.items()}
        for current_grid_distance, current_unit in current_unit_map.unit_dict.items():
            if current_unit.id not in existing_ids:
                new_grid_distance = [
                    current_grid_distance[0] + most_common_grid_distance_offset[0],
                    current_grid_distance[1] + most_common_grid_distance_offset[1]
                ]
                if tuple(new_grid_distance) not in self.unit_dict:
                    self.add_unit(tuple(new_grid_distance), current_unit)



    

            # left_frame_distance = unit.x
            # right_frame_distance = ai_resolution[0] - (unit.x + unit.width_px)
            # tolerance = 10
            # if (left_frame_distance > tolerance and right_frame_distance > tolerance):
            #     translated_unit = ScaffoldUnit(id, unit.x - total_x_diff, unit.y - total_y_diff, unit.width_px, unit.height_px, unit.width_m, unit.height_m)
            #     self.add_unit(id, translated_unit)

class ScaffoldUnit:
    def __init__(self, id, x, y, width_px, height_px, width_m, height_m):
        self.id = id
        self.x = x
        self.y = y
        self.width_px = width_px
        self.height_px = height_px
        self.width_m = width_m
        self.height_m = height_m

    def center_point(self):
        return (self.x + self.width_px / 2, self.y + self.height_px / 2)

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
current_unit_map = UnitMap()

stereo_resolution = (1280, 800)
ai_resolution = (320, 320)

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
    scale = 2.0
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    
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
            black,
        )

        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), blue, 2)

    # Show the frame (resized for better viewing)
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
        #nn_archive = dai.NNArchive("C:\\Users\\AndreasGeisler\\Desktop\\oakctl_test\\my-examples\\scaffold_object_detection2\\yolo11_700finetune39_best.rvc2.tar.xz")
        # nn_archive = dai.NNArchive("C:\\Users\\AndreasGeisler\\Desktop\\oakctl_test\\my-examples\\scaffold_object_detection2\\yolo11_320x320.rvc2.tar.xz")
        nn_archive = dai.NNArchive("C:\\Users\\AndreasGeisler\\Desktop\\oakctl_test\\my-examples\\scaffold_object_detection2\\yolo11_720finetue116_best.rvc2.tar.xz")
        detectionNetwork = pipeline.create(dai.node.DetectionNetwork).build(cameraNode, nn_archive)
        labelMap = detectionNetwork.getClasses()

        #object tracking
        objectTracker = pipeline.create(dai.node.ObjectTracker)
        objectTracker.setTrackerType(dai.TrackerType.SHORT_TERM_IMAGELESS)
        objectTracker.setTrackerIdAssignmentPolicy(dai.TrackerIdAssignmentPolicy.UNIQUE_ID)
        objectTracker.setTrackerThreshold(0.7)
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
        counter = 0
        n_frames_with_detections = 0
        last_time = time.monotonic()
        fps = 0.0
        alpha = 0.1   # smoothing factor (0.05–0.2 sinnvoll)

        maxDisparity = 1
        colorMap = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_JET)
        colorMap[0] = [0, 0, 0]  # to make zero-disparity pixels black

        trackletsData = []
        total_x_diff, total_y_diff = 0, 0

    while pipeline.isRunning():
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            fps = alpha * instant_fps + (1 - alpha) * fps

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
                "NN fps: {:.2f}".format(fps),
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
            final_unit_map.draw_map("final")
            #abfragen ob es der erste frame ist
            if(n_frames_with_detections == 1):
                current_unit_map.add_units_from_tracking(trackletsData, frame, npDepth)
                final_unit_map = copy.deepcopy(current_unit_map)
                current_unit_map.remove_all_units()
            else:
                current_unit_map.add_units_from_tracking(trackletsData, frame, npDepth)
                #TODO logic for when no detections are there for a short time (current unit map becomes useless)
                final_unit_map.update_from_unit_map(current_unit_map)
                current_unit_map.remove_all_units()

        if cv2.waitKey(1) == ord("q"):
            pipeline.stop()
            break
        if cv2.waitKey(1) == ord("c"):
            final_unit_map.remove_all_units()
            current_unit_map.remove_all_units()

