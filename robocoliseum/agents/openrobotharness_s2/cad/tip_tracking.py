"""Observation-only tapered endpoint tracking, plus depth-free constrained localization."""
import cv2
import numpy as np


def find_tapered_tip(rgb, predicted_uv, anchor_uv, *, radius_px=None, polarity='dark',
                     tip_rgb=None, roi=None):
    """Look for a contrasting tapered end near an FK prediction in a side view.

    ``anchor_uv`` is a pixel on the shaft toward its held end, usually the
    projected grasp. No assumptions on camera roll or tool color beyond polarity.
    """
    def reject(reason):
        return dict(ok=False, reason=reason)

    pred, pivot = np.asarray(predicted_uv, float), np.asarray(anchor_uv, float)
    if pred.shape != (2,) or pivot.shape != (2,):
        return reject('invalid_prediction')
    length = np.linalg.norm(pred - pivot)
    if not np.isfinite(length) or length < 20:
        return reject('foreshortened_view')
    axis = (pred - pivot) / length
    across = np.array([-axis[1], axis[0]])
    radius = float(radius_px if radius_px is not None else max(15., 0.26 * length))
    if not np.isfinite(radius) or radius <= 0:
        return reject('invalid_radius')
    h, w = rgb.shape[:2]
    lo = np.maximum(np.floor(pred - 1.8*radius).astype(int), 0)
    hi = np.minimum(np.ceil(pred + 1.8*radius).astype(int), [w, h])
    if roi is not None:
        bounds = np.asarray(roi, int).reshape(2, 2)
        lo, hi = np.maximum(lo, bounds.min(0)), np.minimum(hi, bounds.max(0))
    if min(hi - lo) < 15:
        return reject('outside_frame')
    crop = rgb[lo[1]:hi[1],lo[0]:hi[0],:3]
    if tip_rgb is not None:
        color = np.asarray(tip_rgb, dtype=float).reshape(3)
        gray = np.linalg.norm(crop.astype(float)-color, axis=2) / np.sqrt(3.)
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        if polarity == 'bright':
            gray = 255 - gray
    dark, light = np.percentile(gray, [1, 80])
    if light - dark < 40:
        return reject('poor_contrast')
    mask = gray < dark + 0.42*(light - dark)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    candidates = []
    for k in range(1, n):
        size = stats[k, cv2.CC_STAT_AREA]
        if size < 20 or size > mask.size * 0.32:
            continue
        y, x = np.nonzero(labels == k)
        pts = np.column_stack((x,y)) + lo + .5
        t, s = ((pts-pred) @ np.column_stack((axis, across))).T
        span = float(np.ptp(t))
        if not 7 <= span <= 0.65*length or np.ptp(s) > 1.25*span or size / span**2 < .08:
            continue
        # Fit the midpoints of transverse chords so unequal tip and shaft
        # widths do not bias the axis toward the broad shoulder.
        edges = np.linspace(t.min(), t.max(), min(20,max(6,int(span//2)))+1)
        mids, widths = [], []
        for l, r in zip(edges, edges[1:]):
            stripe = s[(t>=l) & (t<=r)]
            if stripe.size:
                mids.append((.5*(l+r), .5*(stripe.max()+stripe.min())))
                widths.append(np.ptp(stripe) + 1.)
        if len(mids) < 6:
            continue
        ts, ss = np.array(mids).T
        slope, offset = np.polyfit(ts, ss, 1)
        spread = np.median(abs(ss-offset-slope*ts))
        cap = max(2, len(mids)//4)
        taper = np.median(widths[-cap:]) / np.median(widths[:cap])
        if abs(slope) > .6 or spread > max(1., .055*span) or taper > .68:
            continue
        heading = axis + slope*across
        heading /= np.linalg.norm(heading)
        along = pts @ heading
        end = pts[along > along.max() - 1.6].mean(axis=0) + heading * .95
        if np.linalg.norm(pred-end) > radius or min(*(end-lo), *(hi-end)) < 1.:
            continue
        score = np.linalg.norm(pred-end) / radius + taper + spread / span
        candidates.append((score, end, heading, span, taper))
    if not candidates:
        return reject('no_clear_taper')
    candidates.sort(key=lambda c: c[0])
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .18:
        return reject('ambiguous_endpoint')
    score, end, heading, span, taper = candidates[0]
    return dict(ok=True, uv=end.round(2).tolist(), axis_uv=heading.round(4).tolist(),
                offset_px=np.round(end-pred,2).tolist(), span_px=round(span,1), taper=round(float(taper),3))


def locate_tapered_tip(views, predicted_xyz, anchor_xyz, *, surface_point=None, surface_normal=None,
                       assume_contact=False, tip_rgb=None, polarity='dark'):
    """Fit endpoint in one or two unannotated RGB views using CameraModel.pixel/ray.

    Each named view has 'image' and 'camera', and optional 'roi', 'predicted_uv',
    'anchor_uv', 'radius_px'. Use a single view only on a known contact plane:
    it allows a *lateral correction* but cannot establish height or contact.
    """
    from .perceive import _AttrDict
    pred = np.asarray(predicted_xyz, dtype=float).reshape(3)
    anchor = np.asarray(anchor_xyz, dtype=float).reshape(3)
    out = _AttrDict(ok=False, views={}, steps=0)
    rays = []
    if not 1 <= len(views) <= 2:
        return _AttrDict({**out, 'reason':'need_one_or_two_views'})
    for name, v in views.items():
        cam, img = v['camera'], v['image']
        if (cam.width, cam.height) != (img.shape[1], img.shape[0]):
            out['views'][name] = dict(ok=False, reason='calibration_resolution_mismatch')
            continue
        uv = v.get('predicted_uv', cam.pixel(pred, in_frame=False))
        start = v.get('anchor_uv', cam.pixel(anchor, in_frame=False))
        if uv is None or start is None:
            out['views'][name] = dict(ok=False, reason='behind_camera')
            continue
        fit = find_tapered_tip(img, uv, start, roi=v.get('roi'), radius_px=v.get('radius_px'),
                               tip_rgb=tip_rgb, polarity=polarity)
        out['views'][name] = fit
        if fit['ok']:
            o, d = cam.ray(fit['uv'])
            rays.append((o, d / np.linalg.norm(d), float(cam.fx)))
    if not rays:
        return _AttrDict({**out, 'reason':'no_visible_endpoint'})
    plane = surface_point is not None and surface_normal is not None
    if plane:
        p = np.asarray(surface_point, dtype=float).reshape(3)
        n = np.array(surface_normal, dtype=float).reshape(3)
        if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-8:
            return _AttrDict({**out, 'reason':'invalid_plane'})
        n /= np.linalg.norm(n)
    if len(rays) == 2:
        (a,u,fa), (b,v,fb) = rays
        parallax = np.linalg.norm(np.cross(u, v))
        if parallax < .22:
            return _AttrDict({**out, 'reason':'low_parallax'})
        t1,t2 = np.linalg.lstsq(np.column_stack([u,-v]), b-a, rcond=None)[0]
        if min(t1,t2) <= 0:
            return _AttrDict({**out, 'reason':'behind_camera'})
        q1,q2 = a+t1*u,b+t2*v
        gap = np.linalg.norm(q1-q2)
        pitch = np.hypot(t1/fa,t2/fb)
        out.update(ray_gap_mm=round(float(gap*1000), 2),
                   pixel_uncertainty_mm=round(float(1000*pitch/parallax),2))
        if gap > 2.0*pitch:
            return _AttrDict({**out, 'reason':'ray_mismatch'})
        tip = 0.5*(q1+q2)
        out['source'] = 'stereo'
        if plane:
            out['signed_height_mm'] = round(float((tip-p) @ n)*1000, 2)
    else:
        if not plane or not assume_contact:
            return _AttrDict({**out, 'reason':'need_stereo_or_confirmed_contact'})
        o,d,f = rays[0]
        if abs(d@n) < .2:
            return _AttrDict({**out, 'reason':'grazing_angle'})
        t = ((p-o)@n) / (d@n)
        if t <= 0:
            return _AttrDict({**out, 'reason':'behind_camera'})
        tip = o+t*d
        out.update(source='contact_assumed', signed_height_mm=None,
                   pixel_uncertainty_mm=round(float(1000*t/f/abs(d@n)), 2))
    residual = tip - pred
    if np.linalg.norm(residual) > .45 * np.linalg.norm(pred-anchor):
        return _AttrDict({**out, 'reason':'implausible_offset'})
    out.update(ok=True, tip_xyz=tip.round(6).tolist())
    if plane:
        tangent = residual - (residual@n)*n
        out['tangent_error_mm'] = np.round(1000*tangent, 2).tolist()
    return _AttrDict(out)
