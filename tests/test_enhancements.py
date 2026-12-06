import numpy as np
import pytest
from facevitals_enhancements import (EnhancedFrontEnd, FaceRoiBuilder, FaceUpscaler,
    LightingCompensator, BackgroundIlluminationCanceller, OcclusionHandler,
    SkinToneAdapter, SpectralRefiner, TemporalResampler)
from facevitals_enhancements._common import HR_BAND
import enhanced_session as enh

def test_package_and_adapter_import():
    assert enh.AVAILABLE, enh.IMPORT_ERROR
    assert enh.EnhancedSession().fe is not None

def test_skin_tone_profiles_and_override():
    for rgb, expected in [((235,200,180),"very_light"),((80,55,40),"dark")]:
        bgr=np.full((60,60,3),rgb[::-1],np.uint8); model=SkinToneAdapter()
        for _ in range(40): model.update(bgr,np.ones((60,60),bool),lighting_ok=True)
        assert model.profile.category==expected
    model.set_category("dark"); assert model.profile.window_sec>8
    with pytest.raises(ValueError): model.set_category("invalid")

def _power(x,fs,f):
    p=np.abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),4096))**2
    hz=np.fft.rfftfreq(4096,1/fs); return p[np.argmin(abs(hz-f))]

def test_lighting_flicker_removal_preserves_pulse_and_detection_boost():
    fs=30.; t=np.arange(300)/fs; pulse=.004*np.sin(2*np.pi*1.2*t)
    light=1+.03*np.sin(2*np.pi*1.5*t+.5)[:,None]*np.array([1.,.5,1.5])
    face=100*light*(1+pulse[:,None]*np.array([.43,1.,.69]))
    clean=BackgroundIlluminationCanceller().cancel(face,120*light)
    assert _power(clean[:,1],fs,1.5)<.05*_power(face[:,1],fs,1.5)
    assert _power(clean[:,1],fs,1.2)>.5*_power(face[:,1],fs,1.2)
    dim=np.full((80,100,3),18,np.uint8)
    assert LightingCompensator.enhance_for_detection(dim).shape==dim.shape

def test_occlusion_builder_and_non_skin_detection():
    polys=FaceRoiBuilder().from_face_box((40,20,100,150))
    assert {"forehead","left_cheek","right_cheek","eye_band","lower_face"}<=set(polys)
    fabric=np.full((100,120,3),(255,0,0),np.uint8)
    mask=np.zeros((100,120),bool); mask[20:80,30:90]=True
    report=OcclusionHandler(min_pixels=30,good_pixels=50).analyze(fabric,{"left_cheek":mask})
    assert report.flags["no_skin_visible"]

def test_resolution_resampling_upscaling_and_hr_band():
    frame=np.zeros((120,160,3),np.uint8)
    up,tr=FaceUpscaler(target_face_px=120).prepare(frame,(50,35,30,30))
    assert up.shape[0]>30
    mapped=tr.to_original(np.array([[40.,48.]]))
    np.testing.assert_allclose(mapped,[[tr.x0+10,tr.y0+12]])
    rng=np.random.default_rng(4); t=np.cumsum(rng.uniform(.025,.045,400))
    tu,xu,fs,gaps=TemporalResampler().resample(t,np.sin(2*np.pi*1.25*t)[:,None],30.)
    assert np.isfinite(xu).all()
    x=np.sin(2*np.pi*(73.3/60)*np.arange(300)/30.)
    assert abs(SpectralRefiner().estimate(x,30.).bpm-73.3)<.5
    assert HR_BAND==(0.7,3.5)

def test_frontend_and_adapter_process_application_roi_boxes():
    fe=EnhancedFrontEnd(use_background=False,min_eff_pixels=10)
    frame=np.full((240,320,3),(95,135,175),np.uint8)
    polys={"forehead":np.array([[115,70],[205,70],[205,100],[115,100]],float),
      "left_cheek":np.array([[100,120],[145,120],[145,160],[100,160]],float),
      "right_cheek":np.array([[175,120],[220,120],[220,160],[175,160]],float)}
    for i in range(5):
        info=fe.process(frame,i/30.,roi_polygons=polys,face_box=(90,40,140,150))
        assert info.lighting is not None and info.occlusion is not None
    session=enh.EnhancedSession()
    boxes={"Forehead":(115,70,205,100),"Left Cheek":(100,120,145,160),"Right Cheek":(175,120,220,160)}
    for i in range(8): assert session.process(frame,i/30.,boxes,(90,40,230,190)) is not None
    assert session.fe.buf


def test_detector_upscaler_tracks_crop_and_maps_landmarks_back_to_frame():
    from types import SimpleNamespace
    session = enh.EnhancedSession()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    full, full_transform = session.prepare_detection_frame(frame)
    assert full is frame
    assert full_transform.scale == 1.0

    session.update_face_detection((120, 70, 160, 130))
    crop, transform = session.prepare_detection_frame(frame)
    assert crop.shape[0] > 60 and crop.shape[1] > 40
    assert transform.scale > 1.0

    detector_h, detector_w = crop.shape[:2]
    point = SimpleNamespace(x=0.5, y=0.5, z=0.0)
    mapped = session.map_detection_landmarks([point], transform, crop.shape, frame.shape)[0]
    expected = transform.to_original(np.array([[detector_w / 2, detector_h / 2]]))[0]
    np.testing.assert_allclose(
        [mapped.x * frame.shape[1], mapped.y * frame.shape[0]], expected
    )

    session.update_face_detection(None)
    session.update_face_detection(None)
    reacquire, reacquire_transform = session.prepare_detection_frame(frame)
    assert reacquire is frame
    assert reacquire_transform.scale == 1.0
