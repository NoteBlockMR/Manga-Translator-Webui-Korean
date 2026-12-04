"""Recover caption continuations using the verified rows' baseline spacing."""
import cv2
import numpy as np


def _spans(rows):
    reference = max(3, float(np.median([r[3]-r[1] for r in rows])))
    baselines = []
    for row in sorted(rows, key=lambda box: (box[1], box[0])):
        for old in baselines:
            overlap = min(row[3], old[3])-max(row[1], old[1])
            gap = max(row[0], old[0])-min(row[2], old[2])
            if overlap >= min(row[3]-row[1], old[3]-old[1])*.5 and gap <= reference*(3 if reference < 12 else 1.2):
                old[:] = [min(row[0], old[0]), min(row[1], old[1]), max(row[2], old[2]), max(row[3], old[3])]
                break
        else:
            baselines.append(list(row))
    groups = []
    for row in sorted(baselines, key=lambda box: (box[1], box[0])):
        for group in groups:
            previous = group[-1]
            h = max(3, float(np.median([r[3]-r[1] for r in group])))
            width = float(np.median([r[2]-r[0] for r in group]))
            left, right = min(r[0] for r in group), max(r[2] for r in group)
            overlap = min(row[2], right)-max(row[0], left)
            if ((.3 if h < 12 else .6) <= (row[3]-row[1])/h <= (3 if h < 12 else 1.7) and
                    .35 <= (row[2]-row[0])/max(1, width) <= 2.8 and
                    overlap >= min(row[2]-row[0], right-left)*.3 and
                    0 <= row[1]-previous[3] <= max(12, h*4)):
                group.append(row)
                break
        else:
            groups.append([row])
    return groups


def extend_rows(seed, rows, support_seed=None, minimum_anchors=1):
    if not rows:
        return []
    result = []
    support_seed = seed if support_seed is None else support_seed
    for group in _spans(rows):
        if len(group) < minimum_anchors:
            result.extend(group)
            continue
        height = max(3., float(np.median([b-y for x, y, r, b in group])))
        centers = np.array([(r[1]+r[3])/2 for r in group])
        differences = np.diff(centers)
        close = differences[(differences >= height*.75) & (differences <= height*2.1)]
        pitch = float(np.median(close)) if len(close) else height*1.5
        indices = np.r_[0, np.cumsum(np.maximum(1, np.rint(differences/max(1, pitch)).astype(int)))]
        if len(group) >= 3:
            fitted_pitch, origin = np.polyfit(indices, centers, 1)
            if height*.85 <= fitted_pitch <= height*2.2:
                pitch = float(fitted_pitch)
                center = float(origin)
            else:
                center = float(centers[0])
        else:
            center = float(centers[0])
        left = max(0, min(r[0] for r in group)-round(height))
        right = min(seed.shape[1], max(r[2] for r in group)+round(height))
        last_index = int(indices[-1])
        def cell(index):
            top = max(0, round(center+index*pitch-pitch/2))
            bottom = min(seed.shape[0], round(center+index*pitch+pitch/2))
            if top >= bottom:
                return None
            patch = (seed[top:bottom, left:right] > 0).astype(np.uint8)
            yy, xx = np.nonzero(patch)
            if len(xx) < max(6, height) or np.mean(patch) > .65:
                return None
            original = any(min(bottom, r[3])-max(top, r[1]) >= min(bottom-top, r[3]-r[1])*.4 for r in group)
            interior = 0 <= index <= last_index
            if not original and not interior:
                # A neighbouring paragraph may cross the edge of this column.
                # Do not recover only its clipped end as a continuation here.
                projection = np.any(support_seed[top:bottom] > 0, axis=0).astype(np.uint8)[None, :]
                joined = cv2.morphologyEx(projection, cv2.MORPH_CLOSE,
                    np.ones((1, max(3, round(height*1.5))), np.uint8))
                _, _, components, _ = cv2.connectedComponentsWithStats(joined, 8)
                for sx, _, sw, _, _ in components[1:]:
                    if min(right, sx+sw) > max(left, sx) and (sx < left-height or sx+sw > right+height):
                        return None
                supported = (support_seed[top:bottom, left:right] > 0).astype(np.uint8)
                if np.count_nonzero(supported) < max(8, height*1.5):
                    return None
                _, labels, stats, _ = cv2.connectedComponentsWithStats(supported, 8)
                shapes = set()
                for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
                    if h >= 2 and area >= 2 and w <= height*3:
                        glyph = (labels[y:y+h, x:x+w] == label).astype(np.uint8)
                        shapes.add(cv2.resize(glyph, (16, 16), interpolation=cv2.INTER_NEAREST).tobytes())
                minimum = 2 if bottom == seed.shape[0] else 3
                if len(shapes) < minimum:
                    return None
            _, supported_x = np.nonzero(support_seed[top:bottom, left:right])
            if len(supported_x) >= 2:
                x1 = max(0, int(supported_x.min())-2)
                x2 = min(right-left, int(supported_x.max())+3)
            else:
                x1, x2 = int(xx.min()), int(xx.max())+1
            return [left+x1, top, left+x2, bottom]
        for index in range(last_index+1):
            box = cell(index)
            if box:
                result.append(box)
        for direction, start in ((-1, -1), (1, last_index+1)):
            for offset in range(3 if height < 12 else 1):
                box = cell(start+direction*offset)
                if box is None:
                    break
                result.append(box)
    # Do not put the same baseline into two OCR crops.
    merged = []
    for row in sorted(result, key=lambda box: (box[1], box[0])):
        for old in merged:
            overlap = min(row[3], old[3])-max(row[1], old[1])
            if overlap >= min(row[3]-row[1], old[3]-old[1])*.6 and min(row[2], old[2])-max(row[0], old[0]) > 0:
                old[:] = [min(row[0], old[0]), min(row[1], old[1]), max(row[2], old[2]), max(row[3], old[3])]
                break
        else:
            merged.append(row)
    return merged
