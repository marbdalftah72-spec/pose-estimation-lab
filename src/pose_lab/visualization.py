"""Visualization without dependencies: ASCII canvas and SVG skeleton rendering."""
from __future__ import annotations
from .skeleton import COCO_EDGES

def ascii_render(pose,width=48,height=24):
    if width<4 or height<4: raise ValueError("canvas too small")
    grid=[[" "]*width for _ in range(height)]
    b=pose.bbox(); span_x=max(1e-9,b[2]-b[0]); span_y=max(1e-9,b[3]-b[1])
    def cell(x,y):
        cx=int((x-b[0])/span_x*(width-1)); cy=int((y-b[1])/span_y*(height-1))
        return cx,cy
    for a_name,b_name in COCO_EDGES:
        if not pose.has(a_name,b_name): continue
        ax,ay=cell(*pose.point(a_name)); bx,by=cell(*pose.point(b_name))
        steps=max(abs(bx-ax),abs(by-ay),1)
        for s in range(steps+1):
            x=round(ax+(bx-ax)*s/steps); y=round(ay+(by-ay)*s/steps)
            grid[y][x]="*"
    for k in pose.keypoints:
        cx,cy=cell(k.x,k.y); grid[cy][cx]="o"
    return "\n".join("".join(row).rstrip() for row in grid)
def svg_render(pose,width=640,height=480,background="#101418",bone="#4cc9f0",joint="#ffd166"):
    sx=width/max(1.0,pose.image_width); sy=height/max(1.0,pose.image_height)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">',
           f'<rect width="100%" height="100%" fill="{background}"/>']
    for a,b in COCO_EDGES:
        if pose.has(a,b):
            pa,pb=pose.point(a),pose.point(b)
            parts.append(f'<line x1="{pa[0]*sx:.1f}" y1="{pa[1]*sy:.1f}" x2="{pb[0]*sx:.1f}" '
                         f'y2="{pb[1]*sy:.1f}" stroke="{bone}" stroke-width="3" stroke-linecap="round"/>')
    for k in pose.keypoints:
        parts.append(f'<circle cx="{k.x*sx:.1f}" cy="{k.y*sy:.1f}" r="5" fill="{joint}">'
                     f'<title>{k.name} ({k.confidence:.2f})</title></circle>')
    parts.append("</svg>")
    return "\n".join(parts)
def keypoint_table(pose):
    lines=["name,x,y,confidence"]
    lines += [f"{k.name},{k.x:.2f},{k.y:.2f},{k.confidence:.3f}" for k in pose.keypoints]
    return "\n".join(lines)
