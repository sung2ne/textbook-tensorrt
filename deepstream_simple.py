# pyds를 사용한 기본 DeepStream 파이프라인

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib
import pyds

def osd_sink_pad_buffer_probe(pad, info, u_data):
    """nvosd 앞에 배치된 probe: 검출 결과를 Python에서 접근"""
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list

    while l_frame:
        frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        l_obj = frame_meta.obj_meta_list

        while l_obj:
            obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            label = obj_meta.obj_label
            conf = obj_meta.confidence
            rect = obj_meta.rect_params
            print(f"  객체: {label} conf={conf:.2f} "
                  f"x={rect.left:.0f} y={rect.top:.0f} "
                  f"w={rect.width:.0f} h={rect.height:.0f}")

            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        try:
            l_frame = l_frame.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK

def main():
    Gst.init(None)

    pipeline = Gst.parse_launch("""
        filesrc location=test_video.mp4 !
        qtdemux ! h264parse ! nvv4l2decoder !
        nvstreammux name=mux batch-size=1 width=1920 height=1080 !
        nvinfer config-file-path=ds_config_infer_primary.txt !
        nvvideoconvert ! nvosd name=osd ! nvvideoconvert !
        fpsdisplaysink video-sink=fakesink sync=false
    """)

    # OSD 앞에 probe 추가
    osd = pipeline.get_by_name("osd")
    osd_sink_pad = osd.get_static_pad("sink")
    osd_sink_pad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    pipeline.set_state(Gst.State.PLAYING)

    loop = GLib.MainLoop()
    try:
        loop.run()
    except KeyboardInterrupt:
        pass

    pipeline.set_state(Gst.State.NULL)

if __name__ == "__main__":
    main()
