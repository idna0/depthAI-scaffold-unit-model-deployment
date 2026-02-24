#!/usr/bin/env python3

from pathlib import Path
import cv2
import depthai as dai
import numpy as np
import time

intrinsic_parameters = None

with dai.Device() as device:
    calibData = device.readCalibration()
    intrinsic_parameters = calibData.getCameraIntrinsics(dai.CameraBoardSocket.CAM_B)

# Create pipeline
with dai.Pipeline() as pipeline:
    #stereo
    monoLeft = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    monoRight = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = pipeline.create(dai.node.StereoDepth)

    # stereo.initialConfig.algorithmControl.enableSwLeftRightCheck = True
    # stereo.initialConfig.algorithmControl.leftRightCheckThreshold = 10  # Set threshold value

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

    qRgb = detectionNetwork.passthrough.createOutputQueue()
    qDet = detectionNetwork.out.createOutputQueue()

    pipeline.start()

    frame = None
    detections = []
    startTime = time.monotonic()
    counter = 0
    color2 = (255, 255, 255)

    # nn data, being the bounding box locations, are in <0..1> range - they need to be normalized with frame width/height
    def frameNorm(frame, bbox):
        normVals = np.full(len(bbox), frame.shape[0])
        normVals[::2] = frame.shape[1]
        return (np.clip(np.array(bbox), 0, 1) * normVals).astype(int)
    
    def median_depth(npArray, point, neighbours = 7):
        h, w = npArray.shape
        point = transform_to_stereo_frame(point)
        x, y = point
        
        x_min = max(0, x - neighbours)
        x_max = min(h, x + neighbours + 1)
        y_min = max(0, y - neighbours)
        y_max = min(w, y + neighbours + 1)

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
        color = (255, 0, 0)
        for detection in detections:
            print(f"Spacial coordinates: {median_depth(npArray, ((detection.xmin + detection.xmax) / 2, (detection.ymin + detection.ymax) / 2))}mm")
            
            bbox = frameNorm(
                frame,
                (detection.xmin, detection.ymin, detection.xmax, detection.ymax),
            )
            cv2.putText(
                frame,
                labelMap[detection.label],
                (bbox[0] + 10, bbox[1] + 20),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.5,
                255,
            )
            cv2.putText(
                frame,
                f"{int(detection.confidence * 100)}%",
                (bbox[0] + 10, bbox[1] + 40),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.5,
                255,
            )
            cv2.putText(
                frame,
                f"tld{median_depth(npArray, (bbox[0], bbox[1]))}", 
                (bbox[0] + 10, bbox[1] + 60),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.5,
                (0, 0, 0),
            )
            cv2.putText(
                #logic for displaying length of bounding box 
                frame,
                f"Length: {compute_length((bbox[0], bbox[1]), (bbox[2], bbox[1]), npArray, intrinsic_parameters)}mm",
                (bbox[0] + 10, bbox[1] + 80),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.5,
                (0, 0, 0),
            )
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)

        # Show the frame
        cv2.imshow(name, frame)

    def transform_to_stereo_frame(pixel):
        stereo_resolution = (1280, 800)
        ai_resolution = (640, 640)
        pixel_x = pixel[0] + (stereo_resolution[0]//2 - ai_resolution[0]//2)
        pixel_y = pixel[1] + (stereo_resolution[1]//2 - ai_resolution[1]//2)
        return (pixel_x, pixel_y)

    maxDisparity = 1

    colorMap = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_JET)
    colorMap[0] = [0, 0, 0]  # to make zero-disparity pixels black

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
        if inRgb is not None:
            frame = inRgb.getCvFrame()
            cv2.putText(
                frame,
                "NN fps: {:.2f}".format(counter / (time.monotonic() - startTime)),
                (2, frame.shape[0] - 4),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.4,
                color2,
            )

        if inDet is not None:
            detections = inDet.detections
            counter += 1

        if frame is not None:
            # cv2.circle(frame, (100, 100), 5, (255, 255, 255), -1)
            # cv2.circle(frame, (400, 100), 5, (255, 255, 255), -1)
            # test_p1 = (100, 100)
            # test_p2 = (400, 100)
            

            # cv2.putText(
            #     frame,
            #     f"Length: {compute_length(test_p1, test_p2, npDepth, intrinsic_parameters)}mm",
            #     (100, 140),
            #     cv2.FONT_HERSHEY_TRIPLEX,
            #     1,
            #     (255, 255, 255),
            # )
            # cv2.putText(
            #     frame,
            #     f"Depth: {median_depth(npDepth, test_p1, 15, frame)}mm",
            #     (100, 180),
            #     cv2.FONT_HERSHEY_TRIPLEX,
            #     1,
            #     (255, 255, 255),
            # )
            displayFrame("rgb", frame, npDepth)
            
        if cv2.waitKey(1) == ord("q"):
            pipeline.stop()
            break
