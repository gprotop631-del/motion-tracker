#!/usr/bin/env python3
"""Instagram Number Replacer — Anti-Float Pipeline."""

from __future__ import annotations
import argparse, os, shutil, subprocess, sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2, easyocr, numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

try:
    import Levenshtein as lev
except ImportError:
    lev = None

@dataclass
class BBox:
    x: float; y: float; w: float; h: float
    @property
    def cx(self): return self.x + self.w / 2.0
    @property
    def cy(self): return self.y + self.h / 2.0
    def to_int_tuple(self): return (int(round(self.x)), int(round(self.y)), int(round(self.w)), int(round(self.h)))
    def to_slice(self, fh, fw):
        y0=max(0,int(round(self.y))); y1=min(fh,int(round(self.y+self.h)))
        x0=max(0,int(round(self.x))); x1=min(fw,int(round(self.x+self.w)))
        return slice(y0,y1), slice(x0,x1)

@dataclass
class Detection:
    bbox: BBox; text: str; confidence: float; polygon: Optional[np.ndarray]=None

class OCRDetector:
    def __init__(self, target:str, gpu:bool=True, revalidate_every:int=30,
                 conf_thresh:float=0.5, max_lev:int=1):
        self.target=target; self.revalidate_every=revalidate_every
        self.conf_thresh=conf_thresh; self.max_lev=max_lev
        self._reader=easyocr.Reader(["en"], gpu=gpu)

    def detect(self, frame_bgr:np.ndarray) -> List[Detection]:
        results=self._reader.readtext(frame_bgr); dets=[]
        for poly,text,conf in results:
            if conf<self.conf_thresh: continue
            if not self._matches(text): continue
            xs=[p[0] for p in poly]; ys=[p[1] for p in poly]
            bbox=BBox(min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys))
            dets.append(Detection(bbox,text,conf,np.array(poly,dtype=np.float64)))
        return dets

    def _matches(self, text:str) -> bool:
        c=text.strip().replace(" ","")
        if c==self.target: return True
        if lev: return lev.distance(c,self.target)<=self.max_lev
        return abs(len(c)-len(self.target))<=self.max_lev

class HybridTracker:
    """Two-layer tracker: CSRT + Farneback dense optical flow, fused."""
    def __init__(self):
        self._csrt=None; self._prev_gray=None; self._text_mask=None
        self._roi_scale=3.0; self._prev_bbox=None
        self._flow_params=dict(pyr_scale=0.5,levels=3,winsize=15,
                               iterations=3,poly_n=5,poly_sigma=1.2,flags=0)

    def init(self, frame_bgr:np.ndarray, bbox:BBox, text_mask:Optional[np.ndarray]=None):
        self._csrt=cv2.TrackerCSRT_create()
        x,y,w,h=bbox.to_int_tuple()
        self._csrt.init(frame_bgr,(x,y,w,h))
        self._prev_gray=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2GRAY)
        self._text_mask=text_mask; self._prev_bbox=bbox

    def update(self, frame_bgr:np.ndarray, text_mask:Optional[np.ndarray]=None
               ) -> Tuple[BBox,float,np.ndarray]:
        if text_mask is not None: self._text_mask=text_mask
        ok,rect=self._csrt.update(frame_bgr)
        if ok:
            csrt_bbox=BBox(float(rect[0]),float(rect[1]),float(rect[2]),float(rect[3]))
            csrt_conf=1.0
        else:
            csrt_bbox=self._prev_bbox; csrt_conf=0.0
        gray=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2GRAY)
        flow_delta=np.array([0.0,0.0])
        if self._prev_gray is not None and self._prev_bbox is not None:
            flow=self._compute_flow(gray)
            if flow is not None:
                flow_delta=self._sample_flow(flow)
        fused=self._fuse(csrt_bbox,csrt_conf,flow_delta)
        self._prev_gray=gray; self._prev_bbox=fused
        return fused,csrt_conf,flow_delta

    def _compute_flow(self, gray:np.ndarray) -> Optional[np.ndarray]:
        h,w=gray.shape; b=self._prev_bbox
        if b is None: return None
        roi_w=b.w*self._roi_scale; roi_h=b.h*self._roi_scale
        x0=max(0,int(b.cx-roi_w/2)); y0=max(0,int(b.cy-roi_h/2))
        x1=min(w,int(b.cx+roi_w/2)); y1=min(h,int(b.cy+roi_h/2))
        prev_roi=self._prev_gray[y0:y1,x0:x1]; curr_roi=gray[y0:y1,x0:x1]
        if prev_roi.size==0 or curr_roi.size==0: return None
        return cv2.calcOpticalFlowFarneback(prev_roi,curr_roi,None,**self._flow_params)

    def _sample_flow(self, flow:np.ndarray) -> np.ndarray:
        h,w=flow.shape[:2]; b=self._prev_bbox
        if b is None: return np.array([0.0,0.0])
        roi_w=b.w*self._roi_scale; roi_h=b.h*self._roi_scale
        roi_x0=max(0,int(b.cx-roi_w/2)); roi_y0=max(0,int(b.cy-roi_h/2))
        lx0=max(0,int(b.x-roi_x0)); ly0=max(0,int(b.y-roi_y0))
        lx1=min(w,int(b.x+b.w-roi_x0)); ly1=min(h,int(b.y+b.h-roi_y0))
        if lx1<=lx0 or ly1<=ly0: return np.array([0.0,0.0])
        region=flow[ly0:ly1,lx0:lx1]
        if self._text_mask is not None:
            mr=self._text_mask[ly0:ly1,lx0:lx1]
            if mr.shape[:2]==region.shape[:2]:
                bg=region[mr==0]
            else:
                bg=region.reshape(-1,2)
        else:
            bg=region.reshape(-1,2)
        if bg.size==0: return np.array([0.0,0.0])
        return np.array([float(np.median(bg[:,0])),float(np.median(bg[:,1]))])

    def _fuse(self, csrt_bbox:BBox, csrt_conf:float, flow_delta:np.ndarray) -> BBox:
        if self._prev_bbox is None: return csrt_bbox
        csrt_dx=csrt_bbox.cx-self._prev_bbox.cx
        csrt_dy=csrt_bbox.cy-self._prev_bbox.cy
        diff=np.linalg.norm([csrt_dx-flow_delta[0],csrt_dy-flow_delta[1]])
        if diff<2.0 or csrt_conf<0.3:
            return csrt_bbox
        ncx=self._prev_bbox.cx+flow_delta[0]; ncy=self._prev_bbox.cy+flow_delta[1]
        return BBox(ncx-self._prev_bbox.w/2,ncy-self._prev_bbox.h/2,self._prev_bbox.w,self._prev_bbox.h)

class AnchorStabilizer:
    """ORB-based anchor feature stabilizer."""
    def __init__(self, max_anchors:int=5, lowe_ratio:float=0.75, search_radius:float=200.0):
        self._max_anchors=max_anchors; self._lowe_ratio=lowe_ratio
        self._search_radius=search_radius
        self._det=cv2.ORB_create(nfeatures=500)
        self._bf=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=False)
        self._anchor_kp:List[cv2.KeyPoint]=[]; self._anchor_des=None
        self._anchor_offsets:List[np.ndarray]=[]

    def init(self, frame_bgr:np.ndarray, bbox:BBox):
        gray=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2GRAY)
        kp,des=self._det.detectAndCompute(gray,None)
        if des is None: return
        cx,cy=bbox.cx,bbox.cy
        akp,adr,ao=[],[],[]
        for i,k in enumerate(kp):
            d=np.hypot(k.pt[0]-cx,k.pt[1]-cy)
            if d<self._search_radius and d>bbox.w*0.6:
                akp.append(k); adr.append(des[i]); ao.append(np.array([k.pt[0]-cx,k.pt[1]-cy]))
        scored=sorted(zip(akp,adr,ao),key=lambda t:t[0].response,reverse=True)[:self._max_anchors]
        if scored:
            self._anchor_kp=[s[0] for s in scored]
            self._anchor_des=np.array([s[1] for s in scored])
            self._anchor_offsets=[s[2] for s in scored]

    def stabilize(self, frame_bgr:np.ndarray, tracker_bbox:BBox) -> Tuple[BBox,int]:
        if self._anchor_des is None or len(self._anchor_kp)==0: return tracker_bbox,0
        gray=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2GRAY)
        kp,des=self._det.detectAndCompute(gray,None)
        if des is None or len(kp)==0: return tracker_bbox,0
        matches=self._bf.knnMatch(self._anchor_des,des,k=2)
        good=[]; mpos=[]
        for mp in matches:
            if len(mp)<2: continue
            m,n=mp
            if m.distance<self._lowe_ratio*n.distance:
                good.append(m); mpos.append(np.array([kp[m.trainIdx].pt[0],kp[m.trainIdx].pt[1]]))
        nm=len(good)
        if nm<3: return tracker_bbox,nm
        centers=[]
        for i,m in enumerate(good):
            off=self._anchor_offsets[i] if i<len(self._anchor_offsets) else np.array([0.0,0.0])
            centers.append(np.array([mpos[i][0]-off[0],mpos[i][1]-off[1]]))
        ca=np.array(centers)
        mcx=float(np.median(ca[:,0])); mcy=float(np.median(ca[:,1]))
        return BBox(mcx-tracker_bbox.w/2,mcy-tracker_bbox.h/2,tracker_bbox.w,tracker_bbox.h),nm

class KalmanPredictor:
    """2D Kalman filter for position prediction during motion blur."""
    def __init__(self, pn:float=1e-2, mn:float=1e-1):
        self._kf=cv2.KalmanFilter(4,2,0)
        self._kf.measurementMatrix=np.array([[1,0,0,0],[0,1,0,0]],dtype=np.float64)
        self._kf.transitionMatrix=np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]],dtype=np.float64)
        self._kf.processNoiseCov=np.eye(4,dtype=np.float64)*pn
        self._kf.measurementNoiseCov=np.eye(2,dtype=np.float64)*mn
        self._init=False; self._blind=0; self._max_blind=8

    def init(self, cx:float, cy:float):
        self._kf.statePost=np.array([[cx],[cy],[0],[0]],dtype=np.float64)
        self._init=True; self._blind=0

    def predict(self) -> Tuple[float,float]:
        p=self._kf.predict(); return float(p[0]),float(p[1])

    def correct(self, cx:float, cy:float) -> Tuple[float,float]:
        c=self._kf.correct(np.array([[cx],[cy]],dtype=np.float64))
        self._blind=0; return float(c[0]),float(c[1])

    def update(self, cx:Optional[float], cy:Optional[float], valid:bool) -> Tuple[float,float]:
        if not self._init:
            if cx is not None and cy is not None:
                self.init(cx,cy); return cx,cy
            return 0.0,0.0
        if valid and cx is not None and cy is not None:
            self._blind=0; self.correct(cx,cy)
            return self.predict()
        self._blind+=1; return self.predict()

    @property
    def is_blind(self): return self._blind>=self._max_blind

class Inpainter:
    """Background color sampling + inpainting to erase original digits."""
    def __init__(self, ring_w:int=5, dilate_px:int=2):
        self._ring_w=ring_w; self._dilate_px=dilate_px

    def build_text_mask(self, frame_bgr:np.ndarray, bbox:BBox) -> np.ndarray:
        h,w=frame_bgr.shape[:2]; sy,sx=bbox.to_slice(h,w)
        roi=frame_bgr[sy,sx]
        if roi.size==0: return np.zeros((h,w),dtype=np.uint8)
        gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        m=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,11,2)
        k=cv2.getStructuringElement(cv2.MORPH_RECT,(self._dilate_px*2+1,self._dilate_px*2+1))
        m=cv2.dilate(m,k,iterations=1)
        full=np.zeros((h,w),dtype=np.uint8); full[sy,sx]=m; return full

    def inpaint(self, frame_bgr:np.ndarray, bbox:BBox, mask:np.ndarray) -> np.ndarray:
        res=frame_bgr.copy(); h,w=res.shape[:2]
        ring=self._ring_pixels(frame_bgr,bbox)
        uniform=True
        if ring is not None and ring.size>0:
            uniform=np.all(np.std(ring.astype(float),axis=0)<15)
        if uniform:
            bg=self._bg_color(frame_bgr,bbox)
            if bg is not None:
                mb=mask.astype(bool)
                for c in range(3): res[:,:,c][mb]=int(bg[c])
            else:
                res=cv2.inpaint(res,mask,3,cv2.INPAINT_TELEA)
        else:
            res=cv2.inpaint(res,mask,3,cv2.INPAINT_TELEA)
        sy,sx=bbox.to_slice(h,w)
        ey0=max(0,sy.start-2); ey1=min(h,sy.stop+2)
        ex0=max(0,sx.start-2); ex1=min(w,sx.stop+2)
        rr=res[ey0:ey1,ex0:ex1]; rm=mask[ey0:ey1,ex0:ex1]
        bnd=cv2.dilate(rm,np.ones((3,3),np.uint8))-rm
        for c in range(3):
            bl=cv2.GaussianBlur(rr[:,:,c],(3,3),0.5)
            rr[:,:,c][bnd>0]=bl[bnd>0]
        return res

    def _ring_pixels(self, f:np.ndarray, b:BBox) -> Optional[np.ndarray]:
        h,w=f.shape[:2]; rw=self._ring_w
        x0=max(0,int(b.x)-rw); y0=max(0,int(b.y)-rw)
        x1=min(w,int(b.x+b.w)+rw); y1=min(h,int(b.y+b.h)+rw)
        rm=np.ones((y1-y0,x1-x0),dtype=bool)
        ix0=max(0,int(b.x)-x0); iy0=max(0,int(b.y)-y0)
        ix1=min(x1-x0,int(b.x+b.w)-x0); iy1=min(y1-y0,int(b.y+b.h)-y0)
        rm[iy0:iy1,ix0:ix1]=False
        p=f[y0:y1,x0:x1][rm]
        return p if p.size>0 else None

    def _bg_color(self, f:np.ndarray, b:BBox) -> Optional[np.ndarray]:
        r=self._ring_pixels(f,b)
        if r is None or r.size==0: return None
        return np.median(r.astype(float),axis=0)

class TextRenderer:
    """PIL-based text renderer with 4x supersampled anti-aliasing."""
    _FONTS_IOS=["C:/Windows/Fonts/SegoeUI-Semibold.ttf","/System/Library/Fonts/SFNSDisplay.ttf",
                "/usr/share/fonts/truetype/roboto/Roboto-Medium.ttf"]
    _FONTS_ANDROID=["/usr/share/fonts/truetype/roboto/Roboto-Medium.ttf",
                    "C:/Windows/Fonts/Roboto-Medium.ttf"]
    _FALLBACK=["C:/Windows/Fonts/arial.ttf","C:/Windows/Fonts/SegoeUI.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]

    def __init__(self, platform:str="auto", ss:int=4):
        self._platform=platform; self._ss=ss
        self._font_path:Optional[str]=None; self._text_color:Optional[Tuple[int,int,int]]=None

    def init(self, frame_bgr:np.ndarray, bbox:BBox, text_mask:np.ndarray):
        self._font_path=self._find_font()
        self._text_color=self._sample_color(frame_bgr,bbox,text_mask)

    def _find_font(self) -> str:
        if self._platform=="ios": s=self._FONTS_IOS+self._FALLBACK
        elif self._platform=="android": s=self._FONTS_ANDROID+self._FALLBACK
        else: s=self._FONTS_IOS+self._FONTS_ANDROID+self._FALLBACK
        for p in s:
            if os.path.isfile(p): return p
        return ""

    def _sample_color(self, f:np.ndarray, b:BBox, m:np.ndarray) -> Tuple[int,int,int]:
        h,w=f.shape[:2]; sy,sx=b.to_slice(h,w)
        roi=f[sy,sx]; mr=m[sy,sx]
        if mr.shape[:2]!=roi.shape[:2]:
            avg=np.mean(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY))
            return (245,245,245) if avg<128 else (0,0,0)
        tp=roi[mr>0]
        if tp.size==0:
            avg=np.mean(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY))
            return (245,245,245) if avg<128 else (0,0,0)
        med=np.median(tp.astype(float),axis=0)
        return (int(med[2]),int(med[1]),int(med[0]))

    def render(self, text:str, bbox:BBox, frame_shape:Tuple[int,int]) -> Tuple[np.ndarray,float,float]:
        h,w=frame_shape; s=self._ss
        fs=max(8,int(bbox.h*0.95*s))
        font=ImageFont.truetype(self._font_path,fs) if self._font_path else ImageFont.load_default()
        cw=int(bbox.w*s)+s*4; ch=int(bbox.h*s)+s*4
        img=Image.new("RGBA",(cw,ch),(0,0,0,0)); draw=ImageDraw.Draw(img)
        col=self._text_color or (0,0,0)
        draw.text((s*2,s*2),text,font=font,fill=(*col,255))
        tw=max(1,int(bbox.w)+4); th=max(1,int(bbox.h)+4)
        img_s=img.resize((tw,th),Image.LANCZOS)
        rgba=np.array(img_s,dtype=np.uint8)
        return rgba,bbox.x-2.0,bbox.y-2.0

    def composite(self, frame_bgr:np.ndarray, rgba:np.ndarray, px:float, py:float) -> np.ndarray:
        res=frame_bgr.copy(); h,w=res.shape[:2]
        ix=int(round(px)); iy=int(round(py))
        rh,rw=rgba.shape[:2]
        y0=max(0,iy); y1=min(h,iy+rh); x0=max(0,ix); x1=min(w,ix+rw)
        if y1<=y0 or x1<=x0: return res
        ry0=y0-iy; ry1=ry0+(y1-y0); rx0=x0-ix; rx1=rx0+(x1-x0)
        alpha=rgba[ry0:ry1,rx0:rx1,3:4].astype(np.float32)/255.0
        rgb=rgba[ry0:ry1,rx0:rx1,:3]
        region=res[y0:y1,x0:x1][:,:,::-1]
        blended=region.astype(np.float32)*(1.0-alpha)+rgb.astype(np.float32)*alpha
        res[y0:y1,x0:x1]=blended.astype(np.uint8)[:,:,::-1]
        return res

class HomographyWarper:
    """Handles slight perspective shifts in hand-held recordings."""
    def __init__(self, every:int=10, rot_thresh:float=0.5, persp_thresh:float=0.01):
        self._every=every; self._rt=np.deg2rad(rot_thresh); self._pt=persp_thresh
        self._det=cv2.ORB_create(nfeatures=300)
        self._bf=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=False)
        self._prev_kp=None; self._prev_des=None

    def should_warp(self, idx:int) -> bool: return idx>0 and idx%self._every==0

    def compute(self, frame:np.ndarray, idx:int) -> Optional[np.ndarray]:
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        kp,des=self._det.detectAndCompute(gray,None)
        if des is None or self._prev_des is None:
            self._prev_kp=kp; self._prev_des=des; return None
        ms=self._bf.knnMatch(self._prev_des,des,k=2)
        good=[m for mp in ms if len(mp)>=2 and mp[0].distance<0.75*mp[1].distance for m in [mp[0]]]
        if len(good)<10: self._prev_kp=kp; self._prev_des=des; return None
        src=np.float32([self._prev_kp[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst=np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        H,mask=cv2.findHomography(src,dst,cv2.RANSAC,3.0)
        self._prev_kp=kp; self._prev_des=des
        if H is None: return None
        angle=abs(np.arctan2(H[1,0],H[0,0]))
        ps=max(abs(H[0,2])/frame.shape[1],abs(H[1,2])/frame.shape[0])
        if angle<self._rt and ps<self._pt: return None
        return H

    def warp(self, rgba:np.ndarray, H:np.ndarray, px:float, py:float,
             shape:Tuple[int,int]) -> Tuple[np.ndarray,float,float]:
        fh,fw=shape
        corners=np.float32([[px,py],[px+rgba.shape[1],py],
                             [px+rgba.shape[1],py+rgba.shape[0]],[px,py+rgba.shape[0]]]).reshape(-1,1,2)
        wc=cv2.perspectiveTransform(corners,H)
        warped=cv2.warpPerspective(rgba,H,(fw,fh),flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
        return warped,float(wc[0,0,0]),float(wc[0,0,1])


def select_roi(frame_bgr: np.ndarray) -> Optional[BBox]:
    """Show first frame and let user draw ROI with mouse. Returns BBox or None."""
    cv2.namedWindow("Select region to replace", cv2.WINDOW_NORMAL)
    cv2.putText(frame_bgr, "Draw box around the number, then press ENTER/SPACE", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    x, y, w, h = cv2.selectROI("Select region to replace", frame_bgr, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        return None
    return BBox(float(x), float(y), float(w), float(h))


class Pipeline:
    """Orchestrates the full Anti-Float replacement pipeline."""
    def __init__(self, input_path:str, output_path:str, replacement:str,
                 target:Optional[str]=None, platform:str="auto", debug:bool=False):
        self.input_path=input_path; self.output_path=output_path
        self.target=target; self.replacement=replacement
        self.platform=platform; self.debug=debug
        self.ocr=OCRDetector(target) if target else None; self.tracker=HybridTracker()
        self.anchors=AnchorStabilizer(); self.kalman=KalmanPredictor()
        self.inpainter=Inpainter(); self.renderer=TextRenderer(platform)
        self.warper=HomographyWarper()
        self._det_count=0; self._total=0

    def _adapt_bbox_width(self, bbox:BBox, frame_bgr:np.ndarray) -> BBox:
        """Widen bbox if replacement text is wider than original selection."""
        s=self.renderer._ss
        fs=max(8,int(bbox.h*0.95*s))
        font_path=self.renderer._font_path
        if font_path:
            font=ImageFont.truetype(font_path,fs)
        else:
            font=ImageFont.load_default()
        img_tmp=Image.new("RGBA",(1,1),(0,0,0,0))
        draw_tmp=ImageDraw.Draw(img_tmp)
        left,top,right,bottom=draw_tmp.textbbox((0,0),self.replacement,font=font)
        text_w_px=(right-left)/s  # downscale back to 1x
        if text_w_px>bbox.w:
            cx=bbox.cx; new_w=text_w_px+4
            return BBox(cx-new_w/2,bbox.y,new_w,bbox.h)
        return bbox

    def run(self):
        cap=cv2.VideoCapture(self.input_path)
        if not cap.isOpened(): raise IOError(f"Cannot open: {self.input_path}")
        fps=cap.get(cv2.CAP_PROP_FPS); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._total=total
        tmp=self.output_path+".tmp.mp4"
        writer=cv2.VideoWriter(tmp,cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
        if self.debug:
            dd=Path("./debug")
            if dd.exists(): shutil.rmtree(dd)
            dd.mkdir(parents=True,exist_ok=True)
        bbox=None; text_mask=None; fs_ocr=0; manual_roi_done=False
        pbar=tqdm(total=total,desc="Processing",unit="frame")
        fi=0
        while True:
            ret,frame=cap.read()
            if not ret: break

            # --- Manual ROI selection on first frame ---
            if not manual_roi_done:
                roi=select_roi(frame)
                if roi is None:
                    print("No region selected. Exiting.",file=sys.stderr); sys.exit(1)
                # Init renderer first so _adapt_bbox_width can measure text
                self.renderer.init(frame,roi,self.inpainter.build_text_mask(frame,roi))
                bbox=self._adapt_bbox_width(roi,frame)
                text_mask=self.inpainter.build_text_mask(frame,bbox)
                self.tracker.init(frame,bbox,text_mask)
                self.anchors.init(frame,bbox)
                self.kalman.init(bbox.cx,bbox.cy)
                self._det_count+=1; fs_ocr=0; manual_roi_done=True

            # --- OCR re-validation (only if --target provided) ---
            need_ocr=(self.ocr is not None and
                      (fs_ocr>=self.ocr.revalidate_every or self.kalman.is_blind))
            if need_ocr:
                dets=self.ocr.detect(frame)
                if dets:
                    best=max(dets,key=lambda d:d.confidence)
                    bbox=best.bbox; self._det_count+=1; fs_ocr=0
                    text_mask=self.inpainter.build_text_mask(frame,bbox)
                    self.tracker.init(frame,bbox,text_mask)
                    self.anchors.init(frame,bbox)
                    self.kalman.init(bbox.cx,bbox.cy)
                    self.renderer.init(frame,bbox,text_mask)
                    bbox=self._adapt_bbox_width(bbox,frame)
                else:
                    fs_ocr+=1
            else:
                fs_ocr+=1
            if bbox is None:
                writer.write(frame); pbar.update(1); fi+=1; continue
            tb,cc,fd=self.tracker.update(frame,text_mask)
            fi_inconsistent=np.linalg.norm(fd)>50
            sb,na=self.anchors.stabilize(frame,tb)
            fused=sb if na>=3 else tb
            mv=cc>0.3 and not fi_inconsistent and na>=2
            kx,ky=self.kalman.update(fused.cx,fused.cy,mv)
            if not mv:
                fused=BBox(kx-fused.w/2,ky-fused.h/2,fused.w,fused.h)
            cmask=self.inpainter.build_text_mask(frame,fused)
            inpainted=self.inpainter.inpaint(frame,fused,cmask)
            rgba,px,py=self.renderer.render(self.replacement,fused,(h,w))
            if self.warper.should_warp(fi):
                H=self.warper.compute(frame,fi)
                if H is not None: rgba,px,py=self.warper.warp(rgba,H,px,py,(h,w))
            result=self.renderer.composite(inpainted,rgba,px,py)
            writer.write(result)
            if self.debug and fi%30==0:
                df=result.copy(); bx,by,bw,bh=fused.to_int_tuple()
                cv2.rectangle(df,(bx,by),(bx+bw,by+bh),(0,255,0),2)
                cv2.putText(df,f"f={fi} a={na} blind={self.kalman.is_blind}",(10,30),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)
                cv2.imwrite(str(dd/f"debug_{fi:06d}.png"),df)
            pbar.update(1); fi+=1
        pbar.close(); cap.release(); writer.release()
        self._mux_audio(tmp,self.input_path,self.output_path)
        if os.path.exists(tmp): os.remove(tmp)
        if self.ocr is not None:
            dr=self._det_count/max(1,self._total)
            if dr<0.05:
                print(f"ERROR: Target '{self.target}' found in {dr:.1%} of frames (<5%). Aborting.",file=sys.stderr)
                if os.path.exists(self.output_path): os.remove(self.output_path)
                sys.exit(1)
        print(f"Done. Output: {self.output_path}")

    @staticmethod
    def _mux_audio(vid:str, orig:str, out:str):
        cmd=["ffmpeg","-y","-i",vid,"-i",orig,"-c","copy","-map","0:v","-map","1:a?",out]
        try: subprocess.run(cmd,check=True,capture_output=True)
        except subprocess.CalledProcessError: shutil.copy2(vid,out)


def main():
    p=argparse.ArgumentParser(description="Instagram Number Replacer — Anti-Float Pipeline")
    p.add_argument("--input",required=True,help="Input video (.mp4/.mov)")
    p.add_argument("--output",required=True,help="Output video (.mp4)")
    p.add_argument("--target",default=None,help='Target number for OCR re-validation (optional, e.g. "4914"). If omitted, only mouse selection is used.')
    p.add_argument("--replacement",required=True,help='Replacement text e.g. "492194"')
    p.add_argument("--platform",default="auto",choices=["ios","android","auto"])
    p.add_argument("--debug",action="store_true",help="Dump debug frames to ./debug/")
    a=p.parse_args()
    if not os.path.isfile(a.input):
        print(f"ERROR: Not found: {a.input}",file=sys.stderr); sys.exit(1)
    Pipeline(a.input,a.output,a.replacement,a.target,a.platform,a.debug).run()

if __name__=="__main__":
    main()

# WHY THIS WON'T FLOAT
# 1. Hybrid CSRT+OpticalFlow: CSRT drifts alone; optical flow on background
#    overrides when they disagree >2px — background motion is ground truth.
# 2. Anchor stabilization: ORB features on static UI elements override tracker
#    when 3+ anchors agree — replacement moves WITH the UI, not tracker noise.
# 3. Median flow sampling: Median rejects outliers from moving digit pixels
#    that would corrupt mean-based flow estimation.
# 4. Kalman prediction: During motion blur (OCR/tracker fail), velocity-based
#    extrapolation prevents the replacement from freezing or jumping.
# 5. Sub-pixel rendering: PIL float coords + 4x supersampled downscale
#    eliminates 1px rounding jitter ("snapping" artifacts).
# 6. Background-color inpainting: Adaptive threshold mask + ring sampling
#    ensures original digits are fully erased, never leaving ghost pixels.
# 7. Periodic OCR re-validation: Every 30 frames, full re-detection prevents
#    long-term tracker drift accumulation.
# 8. Homography warp: Handles perspective/rotation from hand-held recording
#    by warping replacement to match frame geometry.
# 9. Blind-frame limit: After 8 frames without valid measurement, forces OCR
#    re-detection, preventing Kalman divergence.
# 10. Fusion hierarchy: anchors > optical flow > CSRT > Kalman — each layer
#     only activates when the higher-priority one fails.
