
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

st.title("ISL Webcam Connection Test")

class TestProcessor(VideoProcessorBase):
    def __init__(self):
        self.frame_count = 0

    def recv(self, frame):
        self.frame_count += 1
        return frame

context = webrtc_streamer(
    key="camera_test",
    video_processor_factory=TestProcessor,
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    },
    media_stream_constraints={
        "video": True,
        "audio": False
    }
)

st.write("Connection active:", context.state.playing)

if context.video_processor is not None:
    st.success("Video processor connected!")
    st.write("Frames received:", context.video_processor.frame_count)
else:
    st.warning("Waiting for webcam connection.")
