#!/usr/bin/env bash
trtexec --onnx=resnet50.onnx \
        --saveEngine=resnet50.engine \
        --fp16 \
        --memPoolSize=workspace:2048 \
        --useCudaGraph
