"""Affordance Benchmark dashboard.

UI orchestration only: model inference and dataset evaluation remain in the
existing runner/workers. Existing run artifacts are read as-is.
"""
from __future__ import annotations

import base64
import html
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
import gradio as gr
import asyncio
import gradio.utils
import gradio.queueing
import gradio.routes
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageFont

# Gradio 6 eagerly creates a Windows Proactor event loop while constructing
# Blocks. In this environment its socketpair can stall the whole dashboard.
# asyncio.Lock/Event bind lazily when used by Gradio's real server loop.
if sys.platform == "win32":
    gradio.utils.safe_get_lock = lambda: asyncio.Lock()
    gradio.queueing.safe_get_lock = gradio.utils.safe_get_lock
    gradio.utils.safe_get_stop_event = lambda: asyncio.Event()
    gradio.routes.safe_get_stop_event = gradio.utils.safe_get_stop_event
RUNNER = None


def _runner():
    """Import worker registry only on demand; runner scans local datasets."""
    global RUNNER
    if RUNNER is None:
        import importlib
        RUNNER = importlib.import_module("runner")
    return RUNNER

RUNS = PROJECT / "runs"
RUNS.mkdir(exist_ok=True)
MODEL_NAMES = {"affnet":"AffNet (Aff-seg 2024)", "affkernel":"AffKernel", "locate":"LOCATE", "ooal":"OOAL", "uad":"UAD", "affordx":"Afford-X", "m2f_aff":"M2F-AFF"}
MODEL_TASK = {"affnet":"Affordance segmentation", "affkernel":"Affordance segmentation", "locate":"Part grounding", "ooal":"Part grounding", "uad":"Affordance grounding", "affordx":"Task-conditioned prediction", "m2f_aff":"Affordance segmentation"}
MODEL_DATA = {"affnet":"UMD Part Affordance", "affkernel":"IIT-AFF", "locate":"AGD20K", "ooal":"AGD20K", "uad":"AGD20K", "affordx":"COCO-Tasks", "m2f_aff":"UMD Part Affordance"}
MODEL_ORDER = ["affnet", "affkernel", "locate", "ooal", "uad", "affordx", "m2f_aff"]
RESULT_SPLITS = {"affnet":["Test"],"affkernel":["Test"],"locate":["Seen","Unseen"],"ooal":["Seen","Unseen"],"uad":["Unseen"],"affordx":["Test"]}
RESULT_IMAGE_COUNTS = {"affnet":{"Test":"14,020"},"affkernel":{"Test":"2,651"},"locate":{"Seen":"1,675","Unseen":"540"},"ooal":{"Seen":"1,675","Unseen":"540"},"uad":{"Unseen":"540"},"affordx":{"Test":"9,505 unique / 12,600 task-image evals"}}
RESULT_METRICS = {
    "affnet":{"Test":{"mIoU":0.633,"F-beta":0.698}},
    "affkernel":{"Test":{"F-beta (beta²=1.0)":0.866,"F-beta (beta²=0.3)":0.858}},
    "locate":{"Seen":{"KLD (↓)":1.226,"SIM (↑)":0.401,"NSS (↑)":1.177},"Unseen":{"KLD (↓)":1.405,"SIM (↑)":0.372,"NSS (↑)":1.157}},
    "ooal":{"Seen":{"KLD (↓)":0.740,"SIM (↑)":0.577,"NSS (↑)":1.745},"Unseen":{"KLD (↓)":1.070,"SIM (↑)":0.461,"NSS (↑)":1.503}},
    "uad":{"Unseen":{"KLD (↓)":1.878,"SIM (↑)":0.407,"NSS (↑)":1.092,"NSS-0.5 (↑)":2.050}},
    "affordx":{"Test":{"mAP box@0.5":0.452,"mAP mask@0.5":0.390}},
}
DATASET_SPLITS = {"affkernel":["iit_aff_test"],"affnet":["umd_test"],"locate":["agd20k_seen","agd20k_unseen"],"ooal":["agd20k_seen","agd20k_unseen"],"uad":["agd20k_unseen"],"affordx":["coco_tasks"]}
MODEL_INPUT = {"affkernel":None,"affnet":None,"locate":"label","ooal":"label","uad":"text","affordx":"task"}
CUSTOM_IMAGE_ROOT = Path(r"C:\Users\wardk\Downloads")


def _numbered_whatsapp_images(folder, prefix):
    root=CUSTOM_IMAGE_ROOT/folder
    return sorted(root.glob(f"WhatsApp Image {prefix}*.jpeg"),key=lambda p:p.name.casefold())


_CLUTTER_IMAGES=_numbered_whatsapp_images("clutter","2026-11-30 at 11.23.35")
CLUTTER_PRESETS=[
    ("Knife",0),("Bowl",1),("Mug",2),
    ("Cluttered scene (2 objects) 1",3),
    ("Cluttered scene (2 objects) 2",4),
    ("Cluttered scene (3 objects) 3",5),
    ("Cluttered scene (3 objects) 1",6),
]
_GENERALIZATION_IMAGES=_numbered_whatsapp_images("generalization","2026-11-30 at 11.23.")
# Indexes follow the uploaded contact sheet. The user requested swapping items
# 2 and 7 for the matrix row assignment (the teapot and white bowl photos).
GENERALIZATION_PRESETS=[
    {"target":"Knife","target_image":5,"same_function_image":4,
     "same_function":"Pizza cutter"},
    {"target":"Mug","target_image":7,"same_function_image":1,
     "same_function":"Teapot"},
    {"target":"Bowl","target_image":6,"same_function_image":0,
     "same_function":"Lunchbox"},
]
MASK_COLORS = [(0,0,0),(230,25,75),(0,130,200),(245,130,48),(42,157,143),(117,80,160),(233,196,106),(60,160,75),(220,60,190),(145,30,180),(128,128,128),(128,128,0),(0,160,160),(200,50,120),(70,100,220)]
CLASS_LEGENDS = {
    "affnet": [(1,"grasp"),(2,"cut"),(3,"scoop"),(4,"contain"),(5,"pound"),(6,"support"),(7,"wrap-grasp")],
    "affkernel": [(1,"contain"),(2,"cut"),(3,"display"),(4,"engine"),(5,"grasp"),(6,"hit"),(7,"pound"),(8,"support"),(9,"w-grasp")],
}
AFFKERNEL_COLORS = {i:MASK_COLORS[i] for i in range(1,10)}
AFFKERNEL_COLORS[9]=(128,128,128)
# Afford-X marks instances with Afford-X's own pale-yellow mask colour; its red
# confidence boxes are drawn from the detection output, not annotated by hand.
AFFORDX_ANNOTATION=[(1,"affordance instance",(255,225,140))]
GRAYSCALE_ANNOTATION=[(1,"region",(255,255,255))]


def class_color(model, class_id):
    if model=="affkernel": return AFFKERNEL_COLORS.get(int(class_id),(128,128,128))
    return MASK_COLORS[int(class_id)] if 0<=int(class_id)<len(MASK_COLORS) else (128,128,128)


def availability_rows():
    rows = []
    try:
        for item in _runner().availability():
            key = item["model"]
            rows.append([MODEL_NAMES.get(key, item.get("name", key)), MODEL_TASK.get(key,"-"), MODEL_DATA.get(key,"-"), "Available" if item.get("checkpoint_ok") else "Missing", item.get("repo_commit") or "-"])
    except Exception as e:
        return [["Registry unavailable", str(e), "-", "-", "-"]]
    return rows


def collect_results():
    found=[]
    for p in RUNS.glob("*/result.json"):
        try:
            d=json.loads(p.read_text(encoding="utf-8-sig")); d["_path"]=p; d["_mtime"]=p.stat().st_mtime; found.append(d)
        except Exception: pass
    return found


def fnum(v, n=4):
    try: return f"{float(v):.{n}f}"
    except (ValueError,TypeError): return "-"


def official_rows():
    return [
        ["AffNet (Aff-seg 2024)","UMD Part Affordance","Test","Test: mIoU: 0.633; F-beta: 0.698"],
        ["AffKernel","IIT-AFF","Test","Test: F-beta (beta²=1.0): 0.866; F-beta (beta²=0.3): 0.858"],
        ["LOCATE","AGD20K","Seen | Unseen","Seen: KLD (↓): 1.226; SIM (↑): 0.401; NSS (↑): 1.177 | Unseen: KLD (↓): 1.405; SIM (↑): 0.372; NSS (↑): 1.157"],
        ["OOAL","AGD20K","Seen | Unseen","Seen: KLD (↓): 0.740; SIM (↑): 0.577; NSS (↑): 1.745 | Unseen: KLD (↓): 1.070; SIM (↑): 0.461; NSS (↑): 1.503"],
        ["UAD","AGD20K","Unseen","Unseen: KLD (↓): 1.878; SIM (↑): 0.407; NSS (↑): 1.092; NSS-0.5 (↑): 2.050"],
        ["Afford-X","COCO-Tasks","Test","Test: mAP box@0.5: 0.452; mAP mask@0.5: 0.390"],
    ]


def computer_rows():
    gpu = "NVIDIA RTX A1000 Laptop GPU"
    return [
        ["AffNet (Aff-seg 2024)", gpu, "FP32", "1037 × 1014", "43.3", "117.4", "493", "75.3", "Model-only", "13.4"],
        ["AffKernel", gpu, "FP32", "640 × 640", "50.5", "145.8", "395", "85.1", "Model-only", "11.9"],
        ["LOCATE", gpu, "FP32", "224 × 224", "28.2", "-", "114", "22.4", "Model-only", "45.2"],
        ["OOAL", gpu, "FP32", "224 × 224", "136.0", "263.1", "2099", "122.5", "Model-only", "8.2"],
        ["UAD", gpu, "FP32", "1274 × 952", "23.3", "9.8", "191", "15.9", "Model-only", "61.8"],
        ["Afford-X", gpu, "FP32", "1333 × 749", "189.1", "446.9", "2408", "618.7", "Model-only", "1.6"],
    ]


def performance_headers():
    return ["Model","GPU","Precision","Total parameters (M)","FLOPs (G)","Peak VRAM (MB)","Median latency (ms)","Latency scope","Mean throughput (images/s)"]


def pick_model_options():
    return [(MODEL_NAMES[k],k) for k in MODEL_ORDER if k in MODEL_INPUT]


def labels(model, split=""):
    try: return _runner().labels_for(model, split or None)
    except Exception: return []


def set_prompt_controls(model, split=""):
    kind=MODEL_INPUT.get(model)
    opts=labels(model,split)
    if kind=="text": return gr.update(visible=False, choices=[], value=None), gr.update(visible=True, label="Prompt")
    if kind in ("label","task"):
        title="Affordance / task" if kind=="task" else ("Affordance (type or select)" if model=="ooal" else "Affordance")
        return gr.update(visible=True, choices=opts, value=(opts[0] if opts else None), label=title, allow_custom_value=(model=="ooal")), gr.update(visible=False)
    return gr.update(visible=False), gr.update(visible=False)


def repeated_prompt_controls(model, count):
    dropdown_update,text_update=set_prompt_controls(model)
    return tuple(update.copy() for _ in range(count) for update in (dropdown_update,text_update))


def set_generalization_prompt_controls(model):
    return repeated_prompt_controls(model,6)


def run_one(model, file, prompt, threshold, runs=1, warmup=0, output_dir=None, standardized=False):
    if not model or not file: raise gr.Error("Select a model and upload an image.")
    if MODEL_INPUT.get(model)=="task" and not str(prompt or "").strip():
        tasks=labels(model)
        if not tasks: raise gr.Error("Afford-X tasks are unavailable; select a task and try again.")
        prompt=tasks[0]
    out=Path(output_dir) if output_dir else RUNS/f"custom_{model}_{int(time.time()*1000)}"
    out.mkdir(parents=True,exist_ok=True)
    image_path=Path(file); shutil.copyfile(image_path,out/"input.png")
    cmd=_runner().single_image_command(model,image_path,out,int(runs),int(warmup),prompt or None,float(threshold))
    if standardized: cmd=[cmd[0],str(PROJECT/"perf_probe.py"),*cmd[1:]]
    worker_env=None; cudnn_shim=None
    if model=="affordx":
        # PyTorch's single-process Gloo FileStore writes to tempfile.gettempdir().
        # Point it at this run's writable folder instead of the sandbox TEMP.
        worker_tmp=out/"worker_tmp"; worker_tmp.mkdir(parents=True,exist_ok=True)
        worker_env=os.environ.copy(); worker_env["TEMP"]=str(worker_tmp); worker_env["TMP"]=str(worker_tmp)
    elif model=="locate":
        # LOCATE's convolution can fail to select a cuDNN kernel on this GPU.
        # Disable cuDNN for just this worker process via a temporary startup shim.
        worker_tmp=out/"worker_tmp"; worker_tmp.mkdir(parents=True,exist_ok=True)
        cudnn_shim=worker_tmp/"sitecustomize.py"
        cudnn_shim.write_text("import torch\ntorch.backends.cudnn.enabled = False\n",encoding="utf-8")
        worker_env=os.environ.copy()
        existing=worker_env.get("PYTHONPATH","")
        worker_env["PYTHONPATH"]=str(worker_tmp)+(os.pathsep+existing if existing else "")
    proc=subprocess.run(cmd,cwd=PROJECT,capture_output=True,text=True,timeout=3600,env=worker_env)
    if cudnn_shim and cudnn_shim.exists(): cudnn_shim.unlink()
    if proc.returncode: raise gr.Error((proc.stderr or proc.stdout)[-2500:])
    result=_runner().read_result(out) or {}
    return out,result


def image_data(path, max_size=(360,240)):
    try:
        im=Image.open(path).convert("RGB"); im.thumbnail(max_size); import io
        b=io.BytesIO(); im.save(b,format="JPEG",quality=88)
        return "data:image/jpeg;base64,"+base64.b64encode(b.getvalue()).decode()
    except Exception: return ""


def _condition_subtitle(condition, kind, value, metric=None):
    try: value_text=f"{float(value):g}"
    except (TypeError,ValueError): value_text=str(value)
    if kind=="Blur": description=f"Blur radius: {value_text} px"
    elif kind=="Brightness": description=f"Brightness: {value_text}"
    elif kind=="Occlusion": description=f"Occlusion: {value_text}% target area"
    elif kind=="Scale": description=f"Scale: {value_text}× zoom"
    else: description=f"{kind}: {value_text}"
    title=f"Condition {condition} ({description})"
    return title+(f" | {metric}" if metric else "")


def _display_class_ids(ids, model):
    # Both workers store native class IDs. AffKernel IDs follow IIT-AFF's
    # class list, so remapping them to UMD IDs would color the wrong class.
    return np.asarray(ids,dtype=np.uint8)


def _legend_font(size):
    for font_path in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        try: return ImageFont.truetype(font_path,size=size)
        except OSError: pass
    return ImageFont.load_default()


def add_class_legend(image, model, present_ids=None):
    """Draw a compact, readable palette legend at the image's lower right."""
    entries=CLASS_LEGENDS.get(model)
    if not entries: return image
    if present_ids is not None:
        present={int(v) for v in present_ids if int(v)>0}
        entries=[(class_id,name) for class_id,name in entries if class_id in present]
    if not entries: return image
    image=image.convert("RGBA"); w,h=image.size
    draw=ImageDraw.Draw(image,"RGBA")
    font_size=max(16,int(min(w,h)*0.038)); font=_legend_font(font_size)
    pad=max(8,int(font_size*.45)); swatch=max(14,int(font_size*.9)); gap=max(9,int(font_size*.6))
    max_row_width=int(w*.78); rows=[]; current=[]; current_width=0
    for class_id,name in entries:
        text_width=draw.textbbox((0,0),name,font=font)[2]
        item_width=swatch+7+text_width+gap
        if current and current_width+item_width>max_row_width:
            rows.append((current,current_width-gap)); current=[]; current_width=0
        current.append((class_id,name,item_width)); current_width+=item_width
    if current: rows.append((current,current_width-gap))
    row_h=max(swatch,font_size)+int(font_size*.28)
    box_w=min(w-2*pad,max(width for _,width in rows)+2*pad)
    box_h=len(rows)*row_h+2*pad
    x0=w-pad-box_w; y0=h-pad-box_h
    draw.rounded_rectangle((x0,y0,w-pad,h-pad),radius=max(5,int(font_size*.25)),fill=(255,255,255,232),outline=(55,55,55,220),width=1)
    y=y0+pad
    for row,_ in rows:
        x=x0+pad
        for class_id,name,_ in row:
            color=class_color(model,class_id)
            draw.rectangle((x,y+2,x+swatch,y+2+swatch),fill=(*color,255),outline=(35,35,35,255),width=max(1,font_size//12))
            x+=swatch+7
            draw.text((x,y),name,font=font,fill=(32,33,36,255),stroke_width=0)
            x+=draw.textbbox((0,0),name,font=font)[2]+gap
        y+=row_h
    return image.convert("RGB")


def _affordx_overlay(out, inp, ground_truth=False):
    """Render Afford-X's thresholded masks and scored boxes from its worker JSON."""
    try:
        result=json.loads((out/"result.json").read_text(encoding="utf-8-sig"))
        detections=result.get("detections") or []
        predictions=result.get("mask_predictions") or []
        archive_path=next((p.get("mask_archive") for p in predictions if p.get("mask_archive")),None)
        masks=np.load(archive_path,allow_pickle=False)["masks"] if archive_path and Path(archive_path).is_file() else None
    except Exception:
        detections=[]; masks=None
    base=inp.convert("RGBA"); w,h=base.size
    layer=Image.new("RGBA",base.size,(0,0,0,0)); md=ImageDraw.Draw(layer)
    font=_legend_font(max(16,int(min(w,h)*.04))); line=max(3,int(min(w,h)*.008))
    # Results use blue instance masks and green confidence boxes for predictions.
    # Ground truth follows Afford-X's native convention: pale yellow masks and red boxes.
    mask_color=(255,225,140,165) if ground_truth else (0,110,255,118)
    box_color=(235,70,65,255) if ground_truth else (0,210,70,255)
    for detection in detections:
        idx=int(detection.get("mask_index",-1))
        if masks is not None and 0<=idx<len(masks):
            mask=np.asarray(masks[idx])>0
            if mask.shape!=(h,w): mask=np.asarray(Image.fromarray(mask.astype(np.uint8)*255).resize((w,h),Image.Resampling.NEAREST))>0
            rgba=np.zeros((h,w,4),dtype=np.uint8); rgba[mask]=mask_color
            layer=Image.alpha_composite(layer,Image.fromarray(rgba,"RGBA")); md=ImageDraw.Draw(layer)
        box=detection.get("box_xyxy") or []
        if len(box)==4:
            x1,y1,x2,y2=[float(v) for v in box]
            md.rectangle((x1,y1,x2,y2),outline=box_color,width=line)
            if not ground_truth:
                label=f"{float(detection.get('score',0)):.2f}"
                bb=md.textbbox((0,0),label,font=font); tw=bb[2]-bb[0]; th=bb[3]-bb[1]
                lx=max(0,min(w-tw-10,x1)); ly=max(0,y1-th-10)
                md.rectangle((lx,ly,lx+tw+10,ly+th+8),fill=box_color)
                md.text((lx+5,ly+2),label,font=font,fill=(255,255,255,255))
    path=out/"overlay_preview.png"
    Image.alpha_composite(base,layer).convert("RGB").save(path)
    return path


def overlay_path(out, model=None, draw_legend=True, ground_truth=False):
    inp=Image.open(out/"input.png").convert("RGB")
    if model=="affordx": return _affordx_overlay(out,inp,ground_truth=ground_truth)
    try:
        saved=json.loads((out/"result.json").read_text(encoding="utf-8-sig"))
        worker_paths=saved.get("outputs",{})
        worker_overlay=Path(worker_paths.get("overlay", "")) if worker_paths.get("overlay") else out/"mask_overlay.png"
        if model not in CLASS_LEGENDS and worker_overlay.is_file(): return worker_overlay
    except Exception:
        pass
    worker_overlay=out/"mask_overlay.png"
    if model not in CLASS_LEGENDS and worker_overlay.is_file(): return worker_overlay
    classp=out/"mask_classes.png"
    maskp=out/"mask.png"
    if classp.exists():
        ids=np.asarray(Image.open(classp).convert("L").resize(inp.size,Image.Resampling.NEAREST))
        ids=_display_class_ids(ids,model)
        colors=np.asarray([class_color(model,i) for i in range(int(ids.max())+1)],dtype=np.uint8)
        color=colors[np.minimum(ids,len(colors)-1)].astype(np.float32); a=np.asarray(inp).astype(np.float32); alpha=(ids>0)[:,:,None]*0.48
        dest=out/"overlay_preview.png"; Image.fromarray(np.uint8(a*(1-alpha)+color*alpha)).save(dest)
        if model in CLASS_LEGENDS and draw_legend: add_class_legend(Image.open(dest),model,np.unique(ids)).save(dest)
        return dest
    if model in CLASS_LEGENDS and worker_overlay.is_file():
        class_ids=[]
        try:
            result=json.loads((out/"result.json").read_text(encoding="utf-8-sig"))
            class_ids=result.get("class_ids_present",result.get("class_ids",[]))
        except Exception: pass
        dest=out/"overlay_preview.png"
        if draw_legend: add_class_legend(Image.open(worker_overlay),model,class_ids).save(dest)
        else: shutil.copyfile(worker_overlay,dest)
        return dest
    heatp=out/"heatmap.png"
    if heatp.exists():
        heat=np.asarray(Image.open(heatp).convert("L").resize(inp.size,Image.Resampling.BILINEAR),dtype=np.float32)/255.0
        # Match the palette and opacity used by viz.make_overlay/worker views.
        red=np.clip(1.5-np.abs(4*heat-3),0,1); green=np.clip(1.5-np.abs(4*heat-2),0,1); blue=np.clip(1.5-np.abs(4*heat-1),0,1)
        heat_rgb=np.stack([red,green,blue],axis=2)*255.0
        a=np.asarray(inp).astype(np.float32); alpha=(0.65*heat)[:,:,None]
        dest=out/"overlay_preview.png"; Image.fromarray(np.uint8(a*(1-alpha)+heat_rgb*alpha)).save(dest); return dest
    if not maskp.exists(): return out/"input.png"
    mask=Image.open(maskp).convert("L").resize(inp.size,Image.Resampling.NEAREST)
    a=np.asarray(inp).astype(np.float32); m=np.asarray(mask)>0
    color=np.zeros_like(a); color[:,:,0]=255; color[:,:,1]=95; alpha=m[:,:,None]*0.42
    Image.fromarray(np.uint8(a*(1-alpha)+color*alpha)).save(out/"overlay_preview.png")
    return out/"overlay_preview.png"


def single_inference(model, image, prompt, thr, repeats, warmup):
    out,res=run_one(model,image,prompt,thr,repeats,warmup,standardized=True)
    view=overlay_path(out,model)
    hw=res.get("input_hw") or []; shape=f"{hw[1]} × {hw[0]}" if len(hw)==2 else "-"
    scope=res.get("latency_scope") or "Model-only"
    row=[MODEL_NAMES.get(model,model),res.get("gpu_name","-"),str(res.get("precision","-")).upper(),shape,
         fnum(res.get("params_m"),1),fnum(res.get("flops_g"),1),fnum(res.get("vram_peak_mb"),0),
         fnum(res.get("ms_median"),1),scope,fnum(res.get("fps"),1)]
    status=f"Completed: {out.name}"
    if model=="affordx" and res.get("task"):
        status += f" · Task: {res['task']}"
    if model=="affordx" and int(res.get("n_objects",0) or 0)==0:
        status += f" · no instance mask passed the {float(thr):.2f} threshold (worker output is empty)"
    return str(view), [row], status


def dataset_run(model, split, max_images):
    if not model or not split: raise gr.Error("Select a model and split.")
    out=RUNS/f"{model}_{split}_{int(time.time())}"; out.mkdir(parents=True,exist_ok=True)
    try: cmd=_runner().dataset_command(model,split,out,int(max_images or 0))
    except Exception as e: raise gr.Error(str(e))
    log_path=out/"dashboard_run.log"
    with log_path.open("w",encoding="utf-8") as log:
        proc=subprocess.Popen(cmd,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NEW_PROCESS_GROUP",0))
    (out/"dashboard_pid.txt").write_text(str(proc.pid))
    return f"Dataset evaluation started (PID {proc.pid}). Progress log: {log_path}"


def _occlusion_target_area(array, model, image_size):
    """Estimate annotated target-part area for proportional square occlusion."""
    a=np.asarray(array)
    if a.ndim==3: a=a[...,0]
    w,h=image_size
    if a.shape[:2]!=(h,w): a=_resize_array(a,(w,h),nearest=(model in ("affnet","affkernel","affordx")))
    if not a.size: return max(1,min(w,h)**2)
    if model in ("affnet","affkernel","affordx"):
        support=a>0
    else:
        peak=float(np.nanmax(a))
        support=(a>=peak*0.5) if peak>0 else np.zeros(a.shape,dtype=bool)
    area=int(np.count_nonzero(support))
    return area if area else max(1,min(w,h)**2)


def occlusion_geometry(image_size, level, occx=0.5, occy=0.5, center=None, target_area=None):
    """Single source of truth for the occluder square, in image pixels.

    With a ground truth the square is centred on that region and its area is
    the requested percentage of the annotated area, so it overlaps exactly that
    fraction of the GT. Without one it falls back to the short image edge.
    """
    w,h=image_size
    if target_area:
        side=max(1,int(round(np.sqrt(max(1,float(target_area))*float(level)/100))))
    else:
        side=max(1,int(round(min(w,h)*float(level)/100)))
    side=min(side,w,h)
    if center is None:
        cx,cy=float(occx)*w,float(occy)*h
    else:
        cx,cy=float(center[0]),float(center[1])
    x=max(0,min(w-side,int(round(cx-side/2))))
    y=max(0,min(h-side,int(round(cy-side/2))))
    return x,y,side


def perturb(img, kind, level, occx, occy, center=None, target_area=None, occlusion_color=(128,128,128)):
    if kind=="Blur": return img.filter(ImageFilter.GaussianBlur(float(level)))
    if kind in ("Brightness", "Darkness"): return ImageEnhance.Brightness(img).enhance(float(level))
    if kind=="Occlusion":
        x,y,side=occlusion_geometry(img.size,level,occx,occy,center=center,target_area=target_area)
        out=img.copy(); ImageDraw.Draw(out).rectangle((x,y,x+side-1,y+side-1),fill=occlusion_color); return out
    factor=float(level)
    if factor<1.0: raise gr.Error("Scale zoom must be 1.0× or greater.")
    w,h=img.size; crop_w=max(1,int(round(w/factor))); crop_h=max(1,int(round(h/factor)))
    cx,cy=center or (w/2,h/2)
    left=max(0,min(w-crop_w,int(round(cx-crop_w/2)))); top=max(0,min(h-crop_h,int(round(cy-crop_h/2))))
    return img.crop((left,top,left+crop_w,top+crop_h)).resize((w,h),Image.Resampling.LANCZOS)


def perturbation_preview(model, files, blur1, blur2, dark1, dark2, occ1, occ2, scale1, scale2, ox, oy, gt_mask=None):
    """Render all input perturbation conditions without invoking any model."""
    if not files: raise gr.Error("Upload at least one image to preview the conditions.")
    conditions=(("Blur",(blur1,blur2)),("Brightness",(dark1,dark2)),("Occlusion",(occ1,occ2)),("Scale",(scale1,scale2)))
    chunks=["<div class='matrix-copy-shell' style='color:#202124!important;background:#f5f6f8!important;font:inherit;font-size:14px;overflow-x:auto;padding:8px'>",
            "<button type='button' data-copy-matrix style='margin:0 0 8px;padding:5px 10px;border:1px solid #c9cdd4;border-radius:4px;background:#fff;color:#303238;cursor:pointer;font:inherit;font-size:13px'>Copy whole table</button><div class='matrix-copy-content'>",
            f"<div style='color:#202124!important;font-size:16px;font-weight:400;margin-bottom:8px'>{html.escape(MODEL_NAMES.get(model,model or 'Model'))} | Perturbation stability</div>"]
    for file in files[:6]:
        src=Image.open(file).convert("RGB")
        target_area,target_center=annotation_reference(gt_mask,model,src.size)
        chunks.append(f"<table style='width:100%;border-collapse:separate;border-spacing:0 5px;margin-bottom:20px;background:#f5f6f8!important;color:#202124!important'><thead><tr><th style='padding:8px;text-align:left;color:#202124!important;font-weight:400'>Condition</th><th style='padding:8px;color:#202124!important;font-weight:400'>Original input</th><th style='padding:8px;color:#202124!important;font-weight:400'>Condition 1</th><th style='padding:8px;color:#202124!important;font-weight:400'>Condition 2</th></tr></thead><tbody>")
        for kind,levels in conditions:
            cells=[src]
            for n,level in enumerate(levels,1):
                changed=perturb(src,kind,level,ox,oy,center=(target_center if kind=="Occlusion" else None),target_area=(target_area if kind=="Occlusion" else None))
                cells.append(changed)
            descriptions=["",*[_condition_subtitle(n,kind,level) for n,level in enumerate(levels,1)]]
            chunks.append(f"<tr><td style='padding:8px;vertical-align:top;color:#202124!important'>{html.escape(kind)}</td>")
            for im,title in zip(cells,descriptions):
                import io
                im=im.copy(); im.thumbnail((420,300)); buf=io.BytesIO(); im.save(buf,format="JPEG",quality=85)
                uri="data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode()
                title_html=f"<small style='color:#202124!important'>{html.escape(title)}</small><br>" if title else ""
                chunks.append(f"<td style='padding:8px;text-align:center;color:#202124!important'>{title_html}<img draggable='true' title='Right-click to copy image' style='width:100%;max-width:420px;height:210px;object-fit:contain;background:#fff;border:1px solid #d5d8df;border-radius:3px' src='{uri}'></td>")
            chunks.append("</tr>")
        chunks.append("</tbody></table>")
    chunks.append("</div></div>")
    return "".join(chunks)


def render_image_matrix(model, context, headers, rows, legend_class_ids=None):
    """Keep the matrix grid and match the Results image-card style."""
    display_context=str(context)
    for prefix in ("A · ","A | ","B · ","B | ","C · ","C | "):
        if display_context.startswith(prefix):
            display_context=display_context[len(prefix):]
            break
    parts=["<div class='matrix-copy-shell' style='background:#f5f6f8!important;color:#202124!important;padding:10px;font:inherit;font-size:14px'>",
           "<button type='button' data-copy-matrix style='margin:0 0 8px;padding:5px 10px;border:1px solid #c9cdd4;border-radius:4px;background:#fff;color:#303238;cursor:pointer;font:inherit;font-size:13px'>Copy whole table</button>",
           "<div class='matrix-copy-content'>",
           f"<div style='font-size:16px;font-weight:400;margin:0 0 8px;color:#202124!important'>{html.escape(MODEL_NAMES.get(model,model))} | {html.escape(display_context)}</div>",
           "<table style='width:100%;border-collapse:separate;border-spacing:0 5px;table-layout:fixed;background:#f5f6f8!important;color:#202124!important'><thead><tr>"]
    for header in headers:
        parts.append(f"<th style='text-align:left;vertical-align:top;padding:7px;color:#303238!important;font-weight:400'>{html.escape(str(header))}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for cell in row:
            if isinstance(cell,tuple):
                label,path=cell
                safe_caption=html.escape(str(label)) if str(label or "").strip() else "&nbsp;"
                caption=f"<div style='height:3.6em;line-height:1.2;overflow:hidden;margin-bottom:4px;color:#202124!important;font-weight:400'>{safe_caption}</div>"
                if path and Path(str(path)).is_file():
                    data=image_data(path,(520,360))
                    content=f"<div style='width:100%;height:340px;box-sizing:border-box;display:flex;align-items:center;justify-content:center;overflow:hidden;background:#fff;border:1px solid #d5d8df;border-radius:3px'><img draggable='true' title='Right-click to copy image' src='{data}' style='display:block;max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain'></div>"
                else:
                    message=html.escape(str(path)) if path else "Run to display output"
                    content=f"<div style='width:100%;height:340px;box-sizing:border-box;display:flex;align-items:center;justify-content:center;background:#fff;border:1px solid #d5d8df;border-radius:3px;color:#727780'>{message}</div>"
                parts.append(f"<td style='padding:7px;vertical-align:top;color:#202124!important'>{caption}{content}</td>")
            else:
                parts.append(f"<td style='padding:7px;vertical-align:top;color:#202124!important'>{html.escape(str(cell))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    if model in CLASS_LEGENDS and (display_context.startswith("Perturbation") or display_context.startswith("Clutter")):
        parts.append(render_class_legend_html(model,legend_class_ids))
    parts.append("</div></div>")
    return "".join(parts)


def render_class_legend_html(model, class_ids=None):
    entries=CLASS_LEGENDS.get(model,[])
    if class_ids is not None:
        present={int(value) for value in class_ids}
        entries=[entry for entry in entries if entry[0] in present]
    if not entries: return ""
    chips=[]
    for class_id,name in entries:
        color=class_color(model,class_id)
        chips.append(f"<span style='display:inline-flex;align-items:center;gap:7px;margin:5px 14px 5px 0;color:#34383d!important;font-size:15px;font-weight:400;white-space:nowrap'><i style='display:inline-block;width:18px;height:18px;background:rgb{color};border:1px solid #34383d;border-radius:2px'></i>{html.escape(name)}</span>")
    return "<div style='margin:8px 7px 2px;padding-top:4px;color:#34383d!important;font:inherit;font-size:15px'><span style='font-weight:400;margin-right:10px'>Affordance classes</span>"+"".join(chips)+"</div>"


def render_generalization_matrix(model, items, legend_class_ids=None):
    """Results-style matrix with Knife, Mug, and Bowl as rows."""
    parts=["<div class='matrix-copy-shell' style='background:#f5f6f8!important;color:#202124!important;padding:10px;font:inherit;font-size:14px;overflow-x:auto'>",
           "<button type='button' data-copy-matrix style='margin:0 0 8px;padding:5px 10px;border:1px solid #c9cdd4;border-radius:4px;background:#fff;color:#303238;cursor:pointer;font:inherit;font-size:13px'>Copy whole table</button>",
           "<div class='matrix-copy-content'>",
           f"<div style='font-size:16px;font-weight:400;margin:0 0 8px;color:#202124!important'>{html.escape(MODEL_NAMES.get(model,model))} | Generalization</div>",
           "<table style='width:100%;table-layout:fixed;border-collapse:separate;border-spacing:5px 7px;background:#f5f6f8!important;color:#202124!important'><thead><tr>",
           "<th style='width:90px;text-align:left;color:#303238!important;font-weight:400'></th>"]
    for heading in ("Target image","Model output","Similar function, different shape","Model output"):
        parts.append(f"<th style='text-align:left;vertical-align:bottom;padding:5px;color:#303238!important;font-weight:400'>{heading}</th>")
    parts.append("</tr></thead><tbody>")
    for item in items:
        parts.append(f"<tr><th style='text-align:left;vertical-align:top;padding:7px 5px;color:#34383d!important;font-weight:400'>{html.escape(item['target'])}</th>")
        cells=(
            (item.get("target_title","Target"),item.get("target_prompt"),item.get("target_image")),
            ("Model output",item.get("target_prompt"),item.get("target_output")),
            (item.get("same_function"),item.get("same_function_prompt"),item.get("same_function_image")),
            ("Model output",item.get("same_function_prompt"),item.get("same_function_output")),
        )
        for title,prompt,path in cells:
            caption=str(title or "Image")+(f" | {prompt}" if prompt else "")
            if path:
                data=image_data(path,(460,320))
                parts.append(f"<td style='padding:5px;vertical-align:top;color:#303238!important'><div style='height:3.6em;line-height:1.2;overflow:hidden;margin:0 0 5px;font-weight:400'>{html.escape(caption)}</div><img draggable='true' title='Right-click to copy image' src='{data}' style='display:block;width:100%;height:230px;object-fit:contain;background:#fff;border:1px solid #d5d8df;border-radius:3px'></td>")
            else:
                parts.append(f"<td style='padding:5px;vertical-align:top;color:#303238!important'><div style='height:3.6em;line-height:1.2;overflow:hidden;margin:0 0 5px;font-weight:400'>{html.escape(caption)}</div><div style='height:230px;display:flex;align-items:center;justify-content:center;background:#fff;border:1px solid #d5d8df;border-radius:3px;color:#727780'>Run to display output</div></td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    if model in CLASS_LEGENDS:
        parts.append(render_class_legend_html(model,legend_class_ids))
    parts.append("</div></div>")
    return "".join(parts)


def _saved_results_example(model):
    """Locate a plain image, its real GT, and its already-saved Results output."""
    root=Path(_runner().DATASET_ROOT_BY_MODEL[model])
    if model=="affnet":
        run=RUNS/"affnet_umd_full_test_softmax_20261123"; stem="00000_bowl_03"
        image=root/"tools"/"bowl_03"/"bowl_03_00000001_rgb.jpg"
        return {"image":image,"gt":run/"ann"/f"{stem}.png","prediction":run/"pred"/f"{stem}.png","kind":"class","prompt":None,"source_run":run.name}
    if model=="affkernel":
        run=RUNS/"affkernel_iit_test"; stem="00000_00_00000137"
        data=root
        return {"image":data/"rgb"/"00_00000137.jpg","gt":data/"affordances_labels"/"00_00000137.txt","prediction":run/"samples"/f"{stem}.npy","kind":"class","prompt":None,"source_run":run.name}
    if model=="locate":
        run=RUNS/f"{model}_agd20k_seen_verified_full_20261119"; stem="drum_000346"
        split=root/"Seen"/"testset"
        image=split/"egocentric"/"beat"/"drum"/f"{stem}.jpg"
        gt=split/"GT"/"beat"/"drum"/f"{stem}.png"
        return {"image":image,"gt":gt,"prediction":run/"samples"/f"00000_{stem}.npy","kind":"heatmap","prompt":"beat","source_run":run.name}
    if model=="ooal":
        # This existing Seen example has a strong local clean match; the old
        # drum example's clean output was weak.
        run=RUNS/"ooal_agd20k_seen_verified_full_20261119"
        split=root/"Seen"/"testset"; stem="apple_002741"
        image=split/"egocentric"/"eat"/"apple"/f"{stem}.jpg"
        gt=split/"GT"/"eat"/"apple"/f"{stem}.png"
        return {"image":image,"gt":gt,"prediction":None,"kind":"heatmap","prompt":"eat","source_run":run.name}
    if model=="uad":
        run=RUNS/"uad_agd20k_unseen_openai_evalagd_20261125"
        # Use a compact, clearly visible unseen object for the occlusion demo;
        # the skis example is panoramic and its short-edge squares miss the skis.
        gt=root/"Unseen"/"testset"/"GT"/"sip"/"cup"/"cup_002969.png"
        prediction=run/"samples"/"00379_unique_low.npy"
        action,obj=gt.parent.parent.name,gt.parent.name
        split=root/"Unseen"/"testset"
        image=split/"egocentric"/"drink_with"/obj/(gt.stem+".jpg")
        prompt=f"region to {action} the {obj}"
        return {"image":image,"gt":gt,"prediction":prediction,"kind":"heatmap","prompt":prompt,"source_run":run.name}
    if model=="affordx":
        run=RUNS/"affordx_coco_tasks_test_full_20261121"
        result=json.loads((run/"result.json").read_text(encoding="utf-8-sig"))
        item=result["low_score_per_image"][0]
        return {"image":Path(item["input_image"]),"gt":Path(item["ground_truth_mask"]),"prediction":Path(item["mask"]),"kind":"affordx","prompt":item.get("task") or item.get("prompt"),"item":item,"source_run":run.name}
    raise ValueError(f"No saved Results example configured for {model}.")


def _read_reference_array(path, class_text=False):
    path=Path(path)
    if path.suffix.lower()==".npy": return np.asarray(np.load(path,allow_pickle=False))
    if class_text: return np.asarray(np.loadtxt(path,dtype=np.uint8))
    return np.asarray(Image.open(path).convert("L"))


def _resize_array(array, size, nearest=False):
    a=np.asarray(array)
    if a.ndim==3: a=a[...,0]
    mode=Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize(size,mode))


def _reference_zoom_center(reference, gt, image_size):
    """Center zoom on the annotated affordance, rather than the frame center."""
    w,h=image_size; item=reference.get("item",{})
    boxes=item.get("ground_truth_boxes") or []
    if boxes:
        box=boxes[0].get("box_xyxy",boxes[0]) if isinstance(boxes[0],dict) else boxes[0]
        if len(box)==4: return ((float(box[0])+float(box[2]))/2,(float(box[1])+float(box[3]))/2)
    a=np.asarray(gt)
    if a.ndim==3: a=a[...,0]
    if a.shape[:2]!=(h,w): a=_resize_array(a,(w,h),nearest=True)
    if not a.size or float(np.nanmax(a))<=0: return (w/2,h/2)
    if reference.get("kind")=="class" or reference.get("kind")=="ground_truth":
        yy,xx=np.nonzero(a>0)
        if len(xx): return (float(np.median(xx)),float(np.median(yy)))
    # Grounding maps can have a low background floor; focus on their strongest
    # 1% of pixels so a broad floor does not pull the zoom away from the target.
    cutoff=float(np.nanquantile(a,0.99))
    yy,xx=np.nonzero(a>=cutoff)
    if len(xx): return (float(np.median(xx)),float(np.median(yy)))
    return (w/2,h/2)


def _reference_occlusion_center(reference, gt, image_size):
    """Place saved-reference occlusion over its annotated target, not blank center."""
    w,h=image_size; item=reference.get("item",{})
    boxes=item.get("ground_truth_boxes") or []
    if boxes:
        box=boxes[0].get("box_xyxy",boxes[0]) if isinstance(boxes[0],dict) else boxes[0]
        if len(box)==4: return ((float(box[0])+float(box[2]))/2,(float(box[1])+float(box[3]))/2)
    a=np.asarray(gt)
    if a.ndim==3: a=a[...,0]
    if a.shape[:2]!=(h,w): a=_resize_array(a,(w,h),nearest=(reference.get("kind")=="class"))
    if not a.size or float(np.nanmax(a))<=0: return (w/2,h/2)
    if reference.get("kind")=="class" or reference.get("kind")=="ground_truth":
        yy,xx=np.nonzero(a>0)
        if len(xx): return (float(np.median(xx)),float(np.median(yy)))
    cutoff=float(np.nanquantile(a,0.99))
    yy,xx=np.nonzero(a>=cutoff)
    if len(xx):
        weights=np.maximum(a[yy,xx].astype(np.float64),0)
        if float(weights.sum())>0:
            return (float(np.average(xx,weights=weights)),float(np.average(yy,weights=weights)))
        return (float(np.median(xx)),float(np.median(yy)))
    return (w/2,h/2)


def _zoom_reference(array, factor, nearest=False, center=None):
    a=np.asarray(array)
    h,w=a.shape[:2]; crop_w=max(1,int(round(w/float(factor)))); crop_h=max(1,int(round(h/float(factor))))
    cx,cy=center or (w/2,h/2)
    left=max(0,min(w-crop_w,int(round(cx-crop_w/2)))); top=max(0,min(h-crop_h,int(round(cy-crop_h/2))))
    return _resize_array(a[top:top+crop_h,left:left+crop_w],(w,h),nearest=nearest)


def persist_scale_reference_outputs(model):
    """Save the transformed GT used by each scale score beside that run."""
    run_root=RUNS/"perturbation_stability"/model
    completed=[p for p in run_root.glob("*/result.json") if (p.parent/"matrix.html").is_file()]
    if not completed: return False
    result_path=max(completed,key=lambda p:p.stat().st_mtime)
    folder=result_path.parent; result=json.loads(result_path.read_text(encoding="utf-8-sig"))
    ref=_saved_results_example(model)
    ref.update({key:result[key] for key in ("input_image","ground_truth","saved_prediction","prompt") if key in result})
    ref["image"]=Path(ref["input_image"]); ref["gt"]=Path(ref["ground_truth"]); ref["prediction"]=Path(ref["saved_prediction"])
    gt_raw=_read_reference_array(ref["gt"],class_text=(model=="affkernel"))
    with Image.open(ref["image"]) as source_image: zoom_center=_reference_zoom_center(ref,gt_raw,source_image.size)
    nearest=model in ("affnet","affkernel","affordx")
    for record in result.get("conditions",[]):
        if record.get("perturbation")!="Scale":
            record["ground_truth_used"]=str(ref["gt"]); continue
        transformed=_zoom_reference(gt_raw,float(record["value"]),nearest=nearest,center=zoom_center)
        destination=folder/"scale"/f"condition_{record['condition']}"/"ground_truth_used"
        destination.parent.mkdir(parents=True,exist_ok=True)
        if model in ("affnet","affkernel"):
            target=destination.with_suffix(".png")
            Image.fromarray(np.asarray(transformed,dtype=np.uint8)).save(target)
        elif model=="affordx":
            target=destination.with_suffix(".png")
            Image.fromarray((np.asarray(transformed)>0).astype(np.uint8)*255).save(target)
        else:
            target=destination.with_suffix(".npy")
            np.save(target,np.asarray(transformed,dtype=np.float32))
        record["ground_truth_used"]=str(target)
        record["ground_truth_transform"]="Same affordance-centered crop and resize as the scale-perturbed input"
        if record.get("prediction"):
            prediction=record["prediction"] if model=="affordx" else _read_reference_array(record["prediction"])
            record["metrics"]=_metric_label(model,prediction,transformed,ref,"Scale",record["value"])
    result_path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    refresh_saved_matrix_style(model)
    return True


def _grounding_metrics(pred, gt):
    p=np.asarray(pred,dtype=np.float64); q=np.asarray(gt,dtype=np.float64)
    if p.ndim==3: p=p[...,0]
    if q.ndim==3: q=q[...,0]
    if p.shape!=q.shape: q=_resize_array(q,(p.shape[1],p.shape[0]))
    p=np.maximum(p,0); q=np.maximum(q,0)
    p=p/(p.sum()+1e-12); q=q/(q.sum()+1e-12)
    kld=float(np.sum(q*np.log(q/(p+1e-12)+1e-12)))
    sim=float(np.minimum(p,q).sum())
    raw=np.asarray(pred,dtype=np.float64)
    if raw.ndim==3: raw=raw[...,0]
    if raw.shape!=q.shape: raw=_resize_array(raw,(q.shape[1],q.shape[0]))
    std=float(raw.std()); z=(raw-raw.mean())/(std+1e-12)
    fixation=np.asarray(gt,dtype=np.float64)
    if fixation.ndim==3: fixation=fixation[...,0]
    if fixation.shape!=raw.shape: fixation=_resize_array(fixation,(raw.shape[1],raw.shape[0]))
    fixation=(fixation-fixation.min())/(fixation.max()-fixation.min()+1e-12)>0.1
    nss=float(z[fixation].mean()) if fixation.any() else 0.0
    return {"KLD":kld,"SIM":sim,"NSS":nss}


def _mask_iou(pred, gt, multiclass=False):
    p=np.asarray(pred); g=np.asarray(gt)
    if p.ndim==3: p=p[...,0]
    if g.ndim==3: g=g[...,0]
    if p.shape!=g.shape: g=_resize_array(g,(p.shape[1],p.shape[0]),nearest=True)
    if multiclass:
        values=[int(v) for v in np.unique(g) if v>0]
        scores=[]
        for v in values:
            pm=p==v; gm=g==v; union=np.logical_or(pm,gm).sum()
            scores.append(float(np.logical_and(pm,gm).sum()/union) if union else 1.0)
        return {"mIoU":float(np.mean(scores)) if scores else 0.0}
    pm=p>0; gm=g>0; union=np.logical_or(pm,gm).sum()
    return {"Mask IoU":float(np.logical_and(pm,gm).sum()/union) if union else 1.0}


def _box_iou(box_a,box_b):
    if not box_a or not box_b: return None
    a=box_a.get("box_xyxy",box_a) if isinstance(box_a,dict) else box_a
    b=box_b.get("box_xyxy",box_b) if isinstance(box_b,dict) else box_b
    if len(a)!=4 or len(b)!=4: return None
    x1=max(float(a[0]),float(b[0])); y1=max(float(a[1]),float(b[1])); x2=min(float(a[2]),float(b[2])); y2=min(float(a[3]),float(b[3]))
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,float(a[2])-float(a[0]))*max(0,float(a[3])-float(a[1]))
    area_b=max(0,float(b[2])-float(b[0]))*max(0,float(b[3])-float(b[1]))
    union=area_a+area_b-inter
    return inter/union if union else 0.0


def _save_reference_preview(out, model, inp, prediction, kind, result_item=None):
    out.mkdir(parents=True,exist_ok=True); shutil.copyfile(inp,out/"input.png")
    if model=="affordx":
        mask=np.asarray(prediction)
        if mask.ndim==3: mask=mask[...,0]
        binary=(mask>0).astype(np.uint8)
        Image.fromarray(binary*255).save(out/"mask.png")
        item=result_item or {}; boxes=item.get("ground_truth_boxes") if kind=="ground_truth" else item.get("detections",[])
        boxes=boxes or []
        archive=out/"instance_masks.npz"; np.savez_compressed(archive,masks=binary[None,...])
        detections=[]
        for box in boxes:
            row=dict(box) if isinstance(box,dict) else {"box_xyxy":box}
            row["mask_index"]=0; detections.append(row)
        (out/"result.json").write_text(json.dumps({"detections":detections,"mask_predictions":[{"mask_archive":str(archive)}]},indent=2),encoding="utf-8")
    elif kind=="class":
        Image.fromarray(np.asarray(prediction,dtype=np.uint8)).save(out/"mask_classes.png")
    elif kind=="heatmap":
        a=np.asarray(prediction,dtype=np.float32); np.save(out/"heatmap.npy",a)
        normalized=np.clip(a/(max(float(a.max()),1e-12)),0,1)
        Image.fromarray((normalized*255).astype(np.uint8)).save(out/"heatmap.png")
    else:
        mask=np.asarray(prediction)
        if mask.ndim==3: mask=mask[...,0]
        binary=(mask>0).astype(np.uint8)
        Image.fromarray(binary*255).save(out/"mask.png")
        item=result_item or {}; detections=item.get("detections",[])
        archive=out/"instance_masks.npz"; np.savez_compressed(archive,masks=binary[None,...])
        for detection in detections: detection["mask_index"]=0
        (out/"result.json").write_text(json.dumps({"detections":detections,"mask_predictions":[{"mask_archive":str(archive)}]},indent=2),encoding="utf-8")


def _metric_label(model, prediction, gt, reference, perturbed_kind=None, level=None, pred_result=None, zoom_center=None):
    if model in ("affnet","affkernel"):
        values=_mask_iou(prediction,gt,multiclass=False)
    elif model in ("locate","ooal","uad"):
        values=_grounding_metrics(prediction,gt)
    else:
        item=reference.get("item",{})
        pred_mask=_read_reference_array(prediction) if isinstance(prediction,(str,Path)) else np.asarray(prediction)
        if pred_mask.ndim==3: pred_mask=pred_mask[...,0]
        gt_mask=np.asarray(gt)
        if model=="affordx":
            if pred_result is None:
                result_path=Path(prediction).parent/"result.json" if isinstance(prediction,(str,Path)) else None
                if result_path and result_path.is_file():
                    try: pred_result=json.loads(result_path.read_text(encoding="utf-8-sig"))
                    except Exception: pred_result=None
            detections=(pred_result or {}).get("detections") or []
            # Match this image's GT object to the best individual prediction,
            # instead of comparing the GT to the union of every detected object.
            gt_binary=gt_mask>0
            masks=[]
            for entry in (pred_result or {}).get("mask_predictions",[]):
                archive=entry.get("mask_archive") if isinstance(entry,dict) else None
                if not archive or not Path(archive).is_file(): continue
                try:
                    with np.load(archive,allow_pickle=False) as saved_masks:
                        masks.extend(np.asarray(saved_masks["masks"]))
                except Exception:
                    continue
            mask_scores=[]
            for detection in detections:
                idx=int(detection.get("mask_index",-1))
                if not 0<=idx<len(masks): continue
                candidate=np.asarray(masks[idx])>0
                if candidate.shape!=gt_binary.shape:
                    candidate=np.asarray(Image.fromarray(candidate.astype(np.uint8)*255).resize((gt_binary.shape[1],gt_binary.shape[0]),Image.Resampling.NEAREST))>0
                union=np.logical_or(candidate,gt_binary).sum()
                mask_scores.append(float(np.logical_and(candidate,gt_binary).sum()/union) if union else 1.0)
            values={"Mask IoU":max(mask_scores) if mask_scores else _mask_iou(pred_mask,gt_mask)["Mask IoU"]}
            boxes=item.get("ground_truth_boxes") or []
            if detections and boxes:
                with Image.open(reference["image"]) as source_image: width,height=source_image.size
                factor=float(level or 1.0); crop_w=width/factor; crop_h=height/factor
                cx,cy=zoom_center or (width/2,height/2)
                left=max(0,min(width-crop_w,cx-crop_w/2)); top=max(0,min(height-crop_h,cy-crop_h/2))
                per_gt=[]
                for gt_box in boxes:
                    coordinates=gt_box.get("box_xyxy",gt_box) if isinstance(gt_box,dict) else gt_box
                    if len(coordinates)!=4: continue
                    if perturbed_kind=="Scale":
                        coordinates=[max(0,min(width,(float(coordinates[0])-left)*factor)),max(0,min(height,(float(coordinates[1])-top)*factor)),max(0,min(width,(float(coordinates[2])-left)*factor)),max(0,min(height,(float(coordinates[3])-top)*factor))]
                    candidates=[_box_iou(detection,coordinates) for detection in detections]
                    candidates=[score for score in candidates if score is not None]
                    if candidates: per_gt.append(max(candidates))
                if per_gt: values["Box IoU"]=float(np.mean(per_gt))
        else:
            values=_mask_iou(pred_mask,gt_mask)
            if pred_result is None:
                result_path=Path(prediction).parent/"result.json" if isinstance(prediction,(str,Path)) else None
                if result_path and result_path.is_file():
                    try: pred_result=json.loads(result_path.read_text(encoding="utf-8-sig"))
                    except Exception: pred_result=None
            detections=(pred_result or item).get("detections") or []; boxes=item.get("ground_truth_boxes") or []
            pred_box=detections[0] if detections else None; gt_box=boxes[0] if boxes else None
            if gt_box is not None and perturbed_kind=="Scale":
                coordinates=gt_box.get("box_xyxy",gt_box) if isinstance(gt_box,dict) else gt_box
                with Image.open(reference["image"]) as source_image: width,height=source_image.size
                factor=float(level); crop_w=width/factor; crop_h=height/factor
                cx,cy=zoom_center or (width/2,height/2)
                left=max(0,min(width-crop_w,cx-crop_w/2)); top=max(0,min(height-crop_h,cy-crop_h/2))
                gt_box=[max(0,min(width,(float(coordinates[0])-left)*factor)),max(0,min(height,(float(coordinates[1])-top)*factor)),max(0,min(width,(float(coordinates[2])-left)*factor)),max(0,min(height,(float(coordinates[3])-top)*factor))]
            score=_box_iou(pred_box,gt_box)
            if score is not None: values["Box IoU"]=(score)
    return " | ".join(f"{name} {value:.3f}" for name,value in values.items())


def run_saved_reference_matrix(model, thr, blur1, blur2, bright1, bright2, occ1, occ2, scale1, scale2, ox, oy, only_kinds=None):
    """Run the saved example once and persist its A-matrix for model switching."""
    ref=_saved_results_example(model)
    required=[ref["image"],ref["gt"],*([ref["prediction"]] if ref.get("prediction") else [])]
    missing=[str(p) for p in required if not Path(p).is_file()]
    if missing: raise gr.Error("Saved Results example is incomplete: "+", ".join(missing))
    model_runs=RUNS/"perturbation_stability"/model
    previous_folders=sorted(model_runs.glob("*/matrix.html"),key=lambda p:p.parent.name,reverse=True) if model_runs.is_dir() else []
    previous_result={}
    if only_kinds and previous_folders:
        previous_folder=previous_folders[0].parent
        try: previous_result=json.loads((previous_folder/"result.json").read_text(encoding="utf-8-sig"))
        except Exception: previous_result={}
    if only_kinds:
        timestamp=time.strftime("%Y%m%d_%H%M%S_")+str(int(time.time()*1000)%1000).zfill(3)
        base=model_runs/timestamp
    else:
        incomplete=[p for p in model_runs.iterdir() if p.is_dir() and not (p/"matrix.html").is_file() and any(p.glob("*/result.json"))] if model_runs.is_dir() else []
        if incomplete: base=max(incomplete,key=lambda p:p.stat().st_mtime)
        else:
            timestamp=time.strftime("%Y%m%d_%H%M%S_")+str(int(time.time()*1000)%1000).zfill(3)
            base=model_runs/timestamp
    base.mkdir(parents=True,exist_ok=True)
    source=Image.open(ref["image"]).convert("RGB"); source.save(base/"original_input.png")
    gt_raw=_read_reference_array(ref["gt"],class_text=(model=="affkernel"))
    zoom_center=_reference_zoom_center(ref,gt_raw,source.size)
    occlusion_center=_reference_occlusion_center(ref,gt_raw,source.size) if model in ("affnet","locate","ooal","uad","affordx") else None
    if model=="affnet":
        # Center the square on the bowl affordance.
        mask=np.asarray(gt_raw)
        if mask.ndim==3: mask=mask[...,0]
        yy,xx=np.nonzero(mask>0)
        if len(xx):
            occlusion_center=(float(np.median(xx)),float(np.median(yy)))
    if model=="locate":
        # User-marked drum-skin location, in source-image pixels.
        occlusion_center=(400.0,820.0)
    elif model=="ooal":
        # The selected apple fills the image centre; occlude its middle rather
        # than following the off-centre GT hotspot.
        occlusion_center=(source.width/2,source.height/2)
    elif model=="uad":
        # User-marked center on the colored front band of the glass, in source pixels.
        occlusion_center=(200.0,143.0)
        # Official Results used the OpenAI text encoder. Custom-image UAD uses
        # the local encoder; generate its clean baseline with the same encoder
        # as the perturbations so the stability comparison stays consistent.
        local_baseline=base/"local_unperturbed_inference"
        previous_prediction=Path(previous_result.get("saved_prediction","")) if only_kinds and previous_result.get("saved_prediction") else None
        # A cached local-encoder baseline is reusable only for the exact same
        # source image. Avoid comparing this new cup image against the old skis output.
        if previous_result.get("input_image") != str(ref["image"]):
            previous_prediction=None
        if previous_prediction and previous_prediction.is_file():
            ref["prediction"]=previous_prediction
        elif not (local_baseline/"result.json").is_file():
            run_one(model,str(ref["image"]),ref.get("prompt"),thr,1,0,output_dir=local_baseline)
        if not previous_prediction or not previous_prediction.is_file(): ref["prediction"]=local_baseline/"heatmap.png"
        ref["source_run"]="local encoder baseline"
    if model=="ooal":
        # The unperturbed image must be inferred now with the same local model
        # and prompt as the perturbation conditions, not copied from old output.
        previous_clean=Path(previous_result.get("saved_prediction","")) if only_kinds and previous_result.get("saved_prediction") else None
        if previous_clean and previous_clean.is_file():
            ref["prediction"]=previous_clean
        else:
            clean_inference=base/"unperturbed_fresh"
            run_one(model,str(ref["image"]),ref.get("prompt"),thr,1,0,output_dir=clean_inference)
            ref["prediction"]=clean_inference/"heatmap.png"
        ref["source_run"]="fresh local OOAL inference"
    pred_raw=_read_reference_array(ref["prediction"],class_text=False)
    if model=="affordx":
        gt_raw=_read_reference_array(ref["gt"]); pred_raw=_read_reference_array(ref["prediction"])
    occlusion_target_area=_occlusion_target_area(gt_raw,model,source.size)
    if ref["kind"]=="class":
        # Preserve exact class IDs and their discrete edges.
        gt_raw=np.asarray(gt_raw,dtype=np.uint8); pred_raw=np.asarray(pred_raw,dtype=np.uint8)
    else:
        gt_raw=np.asarray(gt_raw,dtype=np.float32); pred_raw=np.asarray(pred_raw,dtype=np.float32)
    clean_dir=base/"unperturbed"; _save_reference_preview(clean_dir,model,ref["image"],pred_raw,ref["kind"],ref.get("item"))
    gt_dir=base/"ground_truth"
    gt_preview_kind="ground_truth" if model=="affordx" else ("class" if ref["kind"]=="class" else "heatmap")
    _save_reference_preview(gt_dir,model,ref["image"],gt_raw,gt_preview_kind,ref.get("item"))
    clean_view=overlay_path(clean_dir,model,draw_legend=False); gt_view=overlay_path(gt_dir,model,draw_legend=False,ground_truth=(model=="affordx"))
    clean_metric=_metric_label(model,pred_raw,gt_raw,ref)
    rows=[]; metric_records=[]
    settings=(("Blur",(blur1,blur2)),("Brightness",(bright1,bright2)),("Occlusion",(occ1,occ2)),("Scale",(scale1,scale2)))
    for kind,levels in settings:
        cells=[(f"Ground truth{(' | '+ref['prompt']) if ref.get('prompt') else ''}",str(gt_view)),(f"Unperturbed run | {clean_metric}",str(clean_view))]
        for condition,level in enumerate(levels,1):
            old_record=next((r for r in previous_result.get("conditions",[]) if r.get("perturbation")==kind and int(r.get("condition",0))==condition),None)
            if only_kinds and kind not in only_kinds and old_record and old_record.get("prediction"):
                old_prediction=Path(old_record["prediction"])
                output_view=overlay_path(old_prediction.parent,model,draw_legend=False)
                old_label=_condition_subtitle(condition,kind,old_record.get('value',level),old_record.get('metrics',''))
                cells.append((old_label,str(output_view))); metric_records.append(old_record)
                continue
            altered=perturb(source,kind,level,ox,oy,center=(zoom_center if kind=="Scale" else (occlusion_center if kind=="Occlusion" and model in ("affnet","locate","ooal","uad","affordx") else None)),target_area=(occlusion_target_area if kind=="Occlusion" else None))
            variant=base/kind.lower()/f"condition_{condition}"; variant.mkdir(parents=True,exist_ok=True)
            image_path=variant/"input.png"; altered.save(image_path)
            output_dir=variant/"output"
            if not (output_dir/"result.json").is_file():
                run_one(model,str(image_path),ref.get("prompt"),thr,1,0,output_dir=output_dir)
            result_dir=output_dir
            output_view=overlay_path(result_dir,model,draw_legend=False)
            if model in ("affnet","affkernel"):
                pred_path=next((result_dir/name for name in ("mask_classes.png","classes.png","mask.png") if (result_dir/name).is_file()),None)
                pred_variant=_read_reference_array(pred_path) if pred_path else np.zeros_like(pred_raw)
            elif model in ("locate","ooal","uad"):
                pred_path=result_dir/"heatmap.png"; pred_variant=np.asarray(Image.open(pred_path).convert("L"),dtype=np.float32) if pred_path.is_file() else np.zeros_like(pred_raw)
            else:
                pred_path=result_dir/"mask.png"; pred_variant=_read_reference_array(pred_path) if pred_path.is_file() else np.zeros_like(pred_raw)
            metric_gt=gt_raw
            if kind=="Scale": metric_gt=_zoom_reference(gt_raw,level,nearest=(ref["kind"]=="class" or model=="affordx"),center=zoom_center)
            metric_prediction=(pred_path if model=="affordx" and pred_path else pred_variant)
            label=_metric_label(model,metric_prediction,metric_gt,ref,kind,level,zoom_center=zoom_center)
            label_text=_condition_subtitle(condition,kind,level,label)
            cells.append((label_text,str(output_view)))
            metric_records.append({"perturbation":kind,"condition":condition,"value":float(level),"metrics":label,"input":str(image_path),"ground_truth_used":str(ref["gt"]),"prediction":str(pred_path) if pred_path else None,"ground_truth_transform":("Same affordance-centered crop and resize as input" if kind=="Scale" else None)})
        rows.append([kind,*cells])
    (base/"result.json").write_text(json.dumps({"model":model,"source_run":ref["source_run"],"input_image":str(ref["image"]),"ground_truth":str(ref["gt"]),"saved_prediction":str(ref["prediction"]),"prompt":ref.get("prompt"),"occlusion_center_px":list(occlusion_center) if occlusion_center else None,"occlusion_target_area_px":occlusion_target_area,"occlusion_fill_rgb":[128,128,128],"unperturbed_metrics":clean_metric,"unperturbed_inference":"Fresh local OOAL inference" if model=="ooal" else None,"metrics_per_output":True,"conditions":metric_records},indent=2),encoding="utf-8")
    table=render_image_matrix(model,"A | Perturbation stability",["Perturbation","Ground truth","Unperturbed run","Condition 1 output","Condition 2 output"],rows)
    (base/"matrix.html").write_text(table,encoding="utf-8")
    status=("Perturbation matrix saved · Occlusion conditions re-run; other saved outputs reused."
            if only_kinds else "Perturbation matrix saved · 8 conditions completed.")
    return table,status


def load_saved_perturbation_matrix(model):
    """Display the most recent completed A-matrix without starting inference."""
    if not model: return "","Select a model."
    folders=sorted((RUNS/"perturbation_stability"/model).glob("*/matrix.html"),key=lambda p:p.parent.name,reverse=True)
    if not folders: return "",f"No saved perturbation run for {MODEL_NAMES.get(model,model)} yet."
    folder=folders[0].parent
    result={}
    try: result=json.loads((folder/"result.json").read_text(encoding="utf-8-sig"))
    except Exception: pass
    status=f"Saved A-matrix loaded · {len(result.get('conditions',[]))} conditions."
    return folders[0].read_text(encoding="utf-8"),status


def _managed_image_run_dirs():
    """Return only user-generated perturbation/custom-image runs eligible for cleanup."""
    candidates=[]
    perturb_root=RUNS/"perturbation_stability"
    if perturb_root.is_dir():
        for model_dir in perturb_root.iterdir():
            if model_dir.is_dir():
                candidates.extend(path for path in model_dir.iterdir() if path.is_dir())
    for pattern in ("custom_*","perturb_*"):
        candidates.extend(path for path in RUNS.glob(pattern) if path.is_dir())
    return sorted(set(candidates),key=lambda path:path.stat().st_mtime,reverse=True)


def _directory_bytes(path):
    total=0
    for item in Path(path).rglob("*"):
        try:
            if item.is_file(): total+=item.stat().st_size
        except OSError:
            continue
    return total


def _format_bytes(value):
    amount=float(value)
    for unit in ("B","KB","MB","GB","TB"):
        if amount<1024 or unit=="TB": return f"{amount:.1f} {unit}"
        amount/=1024


def saved_image_run_choices():
    choices=[]; total=0
    for path in _managed_image_run_dirs():
        size=_directory_bytes(path); total+=size
        relative=path.relative_to(RUNS)
        choices.append((f"{relative} ({_format_bytes(size)})",str(path.resolve())))
    summary=f"{len(choices)} perturbation/custom-image runs · {_format_bytes(total)} total. Official dataset runs are excluded."
    return choices,summary


def refresh_saved_image_run_choices():
    choices,summary=saved_image_run_choices()
    return gr.update(choices=choices,value=None),summary


def delete_saved_image_run(selected,confirmed):
    if not selected: raise gr.Error("Select a saved run first.")
    if not confirmed: raise gr.Error("Check the confirmation box before deleting the selected run.")
    allowed={path.resolve() for path in _managed_image_run_dirs()}
    target=Path(selected).resolve()
    if target not in allowed: raise gr.Error("That folder is outside the selectable image-run list.")
    size=_directory_bytes(target)
    shutil.rmtree(target)
    choices,summary=saved_image_run_choices()
    return gr.update(choices=choices,value=None),False,f"Deleted {target.relative_to(RUNS.resolve())} · freed {_format_bytes(size)}. {summary}"


def refresh_saved_matrix_style(model):
    """Rebuild a completed A-matrix from its saved images without inference."""
    model_runs=RUNS/"perturbation_stability"/model
    completed=[p for p in model_runs.glob("*/result.json") if (p.parent/"matrix.html").is_file()]
    if not completed: return False
    folder=max(completed,key=lambda p:p.stat().st_mtime).parent
    result=json.loads((folder/"result.json").read_text(encoding="utf-8-sig"))
    reference=_saved_results_example(model)
    reference.update({key:result[key] for key in ("input_image","ground_truth","saved_prediction","prompt") if key in result})
    reference["image"]=Path(reference["input_image"]); reference["gt"]=Path(reference["ground_truth"]); reference["prediction"]=Path(reference["saved_prediction"])
    clean_raw=_read_reference_array(reference["prediction"],class_text=(model=="affkernel"))
    gt_raw=_read_reference_array(reference["gt"],class_text=(model=="affkernel"))
    gt_view=overlay_path(folder/"ground_truth",model,draw_legend=False,ground_truth=(model=="affordx"))
    clean_dir=folder/"unperturbed"; clean_metric_prediction=clean_raw
    if model in ("affordx","locate","ooal"):
        fresh_dir=reference["prediction"].parent
        if (fresh_dir/"result.json").is_file() and (fresh_dir/"input.png").is_file():
            clean_dir=fresh_dir
            if model=="affordx": clean_metric_prediction=reference["prediction"]
    clean_view=overlay_path(clean_dir,model,draw_legend=False)
    clean_metric=_metric_label(model,clean_metric_prediction,gt_raw,reference)
    rowmap={}
    for kind in ("Blur","Brightness","Occlusion","Scale"):
        cells=[(f"Ground truth{(' | '+reference['prompt']) if reference.get('prompt') else ''}",str(gt_view)),(f"Unperturbed run | {clean_metric}",str(clean_view))]
        records=sorted((r for r in result.get("conditions",[]) if r.get("perturbation")==kind),key=lambda r:r.get("condition",0))
        for record in records:
            prediction=Path(record["prediction"]) if record.get("prediction") else None
            output_dir=prediction.parent if prediction else folder/kind.lower()/f"condition_{record.get('condition',1)}"/"output"
            output_view=overlay_path(output_dir,model,draw_legend=False)
            value=record.get("value")
            label=_condition_subtitle(record.get('condition'),kind,value,record.get('metrics','-'))
            cells.append((label,str(output_view)))
        if len(cells)==4: rowmap[kind]=[kind,*cells]
    rows=[rowmap[kind] for kind in ("Blur","Brightness","Occlusion","Scale") if kind in rowmap]
    table=render_image_matrix(model,"A | Perturbation stability",["Perturbation","Ground truth","Unperturbed run","Condition 1 output","Condition 2 output"],rows)
    (folder/"matrix.html").write_text(table,encoding="utf-8")
    return True


def perturb_matrix(model, files, prompt, thr, blur1, blur2, dark1, dark2, occ1, occ2, scale1, scale2, ox, oy, gt_mask=None):
    if not files: raise gr.Error("Upload at least one image.")
    rows=[]
    for index,file in enumerate(files[:6]):
        src=Image.open(file).convert("RGB"); base=RUNS/f"perturb_{model}_{int(time.time()*1000)}_{index}"; base.mkdir(parents=True,exist_ok=True)
        srcp=base/"source.png"; src.save(srcp)
        ref,_=run_one(model,str(srcp),prompt,thr,1,0)
        target_path=next((ref/name for name in (("mask_classes.png","mask.png") if model in ("affnet","affkernel","affordx") else ("heatmap.png","mask.png")) if (ref/name).is_file()),None)
        target_area=_occlusion_target_area(_read_reference_array(target_path) if target_path else np.zeros((src.height,src.width)),model,src.size)
        annotated_area,annotated_center=annotation_reference(gt_mask,model,src.size)
        if annotated_area: target_area=annotated_area
        for kind,levels in (("Blur",(blur1,blur2)),("Brightness",(dark1,dark2)),("Occlusion",(occ1,occ2)),("Scale",(scale1,scale2))):
            cells=[("Unperturbed run",overlay_path(ref,model,draw_legend=False))]
            for i,level in enumerate(levels,1):
                altered=perturb(src,kind,level,ox,oy,center=(annotated_center if kind=="Occlusion" else None),target_area=(target_area if kind=="Occlusion" else None)); p=base/f"{kind.lower()}_{i}.png"; altered.save(p)
                result,_=run_one(model,str(p),prompt,thr,1,0)
                view=overlay_path(result,model,draw_legend=False)
                cells.append((_condition_subtitle(i,kind,level),view))
            rows.append([kind,*cells])
    table=render_image_matrix(model,"A | Perturbation stability",["Perturbation","Unperturbed run","Condition 1 output","Condition 2 output"],rows)
    return table, f"Generated perturbation matrix for {min(len(files),6)} image(s)."


def _lowest_sheet_with_metrics(path, model):
    """Add per-image KLD/SIM alongside NSS on grounding lowest-score sheets."""
    if model not in ("locate", "ooal", "uad"):
        return str(path)
    try:
        folder=Path(path).parent
        sidecar=json.loads((folder/"lowest_visuals.json").read_text(encoding="utf-8-sig"))
        result=json.loads((folder/"result.json").read_text(encoding="utf-8-sig"))
        selected=sidecar.get("selected",[])
        rows=result.get("summary",{}).get("per_image") or result.get("per_image") or []
        def norm(value): return str(value or "").replace("/","\\").casefold()
        by_image={}
        for row in rows:
            for field in ("image","ground_truth_heatmap","input_image"):
                value=row.get(field)
                if value: by_image[norm(value)]=row
        image=Image.open(path).convert("RGB")
        draw=ImageDraw.Draw(image); font=ImageFont.load_default()
        background=image.getpixel((0,50))
        columns=max(1,len(selected))
        # Results sheets reserve a left label gutter before the example columns.
        # Center each metric over its actual image column, not the full sheet width.
        gutter=int(round(image.width*0.143))
        col_width=(image.width-gutter)/columns
        for index,selected_image in enumerate(selected):
            row=by_image.get(norm(selected_image))
            if row is None: continue
            values=(row.get("kld"),row.get("sim"),row.get("nss"))
            if any(value is None for value in values): continue
            label=f"KLD: {float(values[0]):.3f} | SIM: {float(values[1]):.3f} | NSS: {float(values[2]):.3f}"
            left=gutter+int(round(index*col_width)); right=gutter+int(round((index+1)*col_width))-1
            draw.rectangle((left,47,right,63),fill=background)
            bbox=draw.textbbox((0,0),label,font=font); text_width=bbox[2]-bbox[0]
            x=left+max(4,(right-left-text_width)//2)
            draw.text((x,50),label,fill=(35,39,42),font=font)
        return image
    except Exception:
        # Preserve the saved Results sheet if it lacks compatible per-image data.
        return str(path)


def qualitative_gallery(model, split, mode):
    if not model: return []
    key=model.lower().replace("afford-x","affordx")
    import re
    wanted=split.lower() if split else ""
    # Filter on folder tokens before opening JSON. This avoids parsing every
    # large dataset result (and prevents "seen" from matching "unseen").
    result_files=[]
    for p in RUNS.glob(f"{key}*/result.json"):
        tokens=re.split(r"[_-]+",p.parent.name.lower())
        if wanted and wanted not in tokens: continue
        result_files.append(p)
    result_files.sort(key=lambda p:("verified_full" in p.parent.name.lower(),p.stat().st_mtime),reverse=True)
    suffix="_lowest" if mode in ("Low-score","Lowest score") else ""
    for result_path in result_files:
        try: d=json.loads(result_path.read_text(encoding="utf-8-sig"))
        except Exception: continue
        dmodel=str(d.get("model","")).lower().replace("afford-x","affordx")
        divide=str(d.get("divide","")).strip().lower()
        if key not in dmodel: continue
        if wanted and divide in ("seen","unseen") and divide!=wanted: continue
        folder=result_path.parent
        for name in (f"qualitative_contact_sheet{suffix}.png",f"qualitative_examples{suffix}.png",f"contact_sheet{suffix}.png"):
            candidate=folder/name
            if candidate.is_file():
                asset=_lowest_sheet_with_metrics(candidate,key) if suffix else str(candidate)
                return [(asset,f"{MODEL_NAMES.get(key,key)} · {split or d.get('dataset','')} · {mode}")]
    # Contact-sheet-only artifacts are also constrained by exact folder token.
    for candidate in sorted(RUNS.glob(f"{key}*/qualitative_contact_sheet{suffix}.png"),key=lambda p:p.stat().st_mtime,reverse=True):
        tokens=re.split(r"[_-]+",candidate.parent.name.lower())
        if not wanted or wanted in tokens:
            asset=_lowest_sheet_with_metrics(candidate,key) if suffix else str(candidate)
            return [(asset,f"{MODEL_NAMES.get(key,key)} · {split} · {mode}")]
    return []


def qualitative_split_choices(model):
    if not model: return []
    key=model.lower().replace("afford-x","affordx")
    return [(s,s) for s in RESULT_SPLITS.get(key,[])]


def update_comparison(model, split=None):
    key=(model or "").lower().replace("afford-x","affordx")
    splits=RESULT_SPLITS.get(key,[])
    selected=split if split in splits else (splits[0] if splits else None)
    metrics=RESULT_METRICS.get(key,{}).get(selected,{})
    names=list(metrics)
    headers=["Dataset split","Images",*names]
    count=RESULT_IMAGE_COUNTS.get(key,{}).get(selected,"-")
    row=[selected or "-",count,*[fnum(v,3) for v in metrics.values()]]
    return gr.update(choices=[(s,s) for s in splits],value=selected),gr.update(headers=headers,value=[row])


def affnet_jaccard_plot():
    candidates=[PROJECT/"aff-seg-eval"/"assets"/"results"/"affnet_UMD_jaccard.csv",Path.home()/"Downloads"/"affnet_UMD_jaccard.csv"]
    csvpath=next((p for p in candidates if p.is_file()),None)
    if csvpath is None: return None
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
        df=pd.read_csv(csvpath)
        fig,ax=plt.subplots(figsize=(9,4.5))
        numeric=[c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric: return None
        df[numeric].plot(kind="bar",ax=ax); ax.set_ylabel("Jaccard index (%)"); ax.set_title("AffNet · Jaccard index by affordance"); ax.grid(axis="y",alpha=.25); fig.tight_layout(); return fig
    except Exception: return None


def affnet_chart_html():
    chart=Path(r"C:\Users\wardk\AppData\Local\Temp\codex-clipboard-9d05271b-9839-4a0d-8d82-6d759f01d49c.png")
    if not chart.is_file():
        return "<p>AffNet Jaccard chart image is unavailable.</p>"
    encoded=base64.b64encode(chart.read_bytes()).decode("ascii")
    return f"<img alt='AffNet · Test Jaccard comparison' style='display:block;width:100%;height:auto' src='data:image/png;base64,{encoded}'>"


def _chosen_prompt(model, selected, typed):
    return typed if MODEL_INPUT.get(model)=="text" else selected


def _output_class_ids(out, model):
    if model not in CLASS_LEGENDS: return []
    try:
        saved=json.loads((Path(out)/"result.json").read_text(encoding="utf-8-sig"))
        ids=saved.get("class_ids_present",saved.get("class_ids",[]))
        if ids: return [int(value) for value in ids if int(value)>0]
    except Exception: pass
    for name in ("mask_classes.png","classes.png"):
        path=Path(out)/name
        if path.is_file():
            values=np.unique(np.asarray(Image.open(path).convert("L")))
            return [int(value) for value in values if int(value)>0]
    return []


def _preset_path(files, index):
    return str(files[index]) if index is not None and index < len(files) else None


def clutter_preview_rows():
    rows=[]
    for title,index in CLUTTER_PRESETS:
        path=_preset_path(_CLUTTER_IMAGES,index)
        rows.append([title,("",path) if path else ("","Upload the missing scene"),("",None)])
    return rows


def launch_clutter(model, records):
    rows=[]; skipped=0; class_ids=set()
    for record in records:
        file=record.get("file")
        if not file:
            skipped+=1
            continue
        prompt=record.get("prompt")
        out,_=run_one(model,file,prompt,0.5,1,0)
        class_ids.update(_output_class_ids(out,model))
        rows.append([record["title"],(prompt or "",str(file)),(prompt or "",str(overlay_path(out,model,draw_legend=False)))])
    if not rows: raise gr.Error("Add at least one image before running the clutter examples.")
    status=f"{len(rows)} image(s) completed; qualitative outputs, no independent ground truth supplied."
    if skipped: status+=f" {skipped} empty image slot(s) skipped."
    return render_image_matrix(model,"Clutter",["Scene","Input image","Model output"],rows,sorted(class_ids)),status


def generalization_preview_items(asset_overrides=None):
    asset_overrides=asset_overrides or {}
    items=[]
    for target_index,preset in enumerate(GENERALIZATION_PRESETS):
        items.append({
            "target":preset["target"],
            "target_image":asset_overrides.get((target_index,"target"),_preset_path(_GENERALIZATION_IMAGES,preset["target_image"])),
            "target_title":preset["target"],
            "same_function":preset["same_function"],
            "same_function_image":asset_overrides.get((target_index,"same"),_preset_path(_GENERALIZATION_IMAGES,preset["same_function_image"])),
        })
    return items


def launch_generalization(model, records):
    if not records: raise gr.Error("Add the target and comparison images first.")
    items=[]; completed=0; class_ids=set()
    for record in records:
        item={key:record.get(key) for key in ("target","target_title","target_prompt","same_function","same_function_prompt")}
        for key in ("target","same_function"):
            file=record.get(f"{key}_image")
            if file:
                prompt=record.get(f"{key}_prompt")
                out,_=run_one(model,file,prompt,0.5,1,0)
                class_ids.update(_output_class_ids(out,model))
                item[f"{key}_output"]=str(overlay_path(out,model,draw_legend=False)); item[f"{key}_image"]=str(file); completed+=1
            else:
                item[f"{key}_image"]=None; item[f"{key}_output"]=None
        items.append(item)
    return render_generalization_matrix(model,items,sorted(class_ids)), f"{completed} image(s) completed; qualitative outputs, no independent ground truth supplied."


ANNOTATIONS = RUNS / "annotations"


def annotation_kind(model):
    if model in CLASS_LEGENDS: return "class"
    if model=="affordx": return "instance"
    return "grayscale"


def annotation_palette(model):
    kind=annotation_kind(model)
    if kind=="class": return [(int(class_id), str(name), class_color(model, int(class_id))) for class_id, name in CLASS_LEGENDS.get(model, [])]
    if kind=="instance": return AFFORDX_ANNOTATION
    return GRAYSCALE_ANNOTATION


def annotation_gt_file(folder, model):
    folder=Path(folder); kind=annotation_kind(model)
    if kind=="class": return folder/"mask_classes.png"
    if kind=="grayscale": return folder/"heatmap.png"
    return folder/"mask.png"


def annotation_choices(model):
    choices=[]
    if not ANNOTATIONS.is_dir(): return choices
    for folder in sorted(ANNOTATIONS.glob(f"{model}_*"),reverse=True):
        mask=annotation_gt_file(folder,model)
        if not mask.is_file(): continue
        try: meta=json.loads((folder/"annotation.json").read_text(encoding="utf-8-sig"))
        except Exception: meta={}
        choices.append((f"{meta.get('name',folder.name)} · {mask.name}",str(mask.resolve())))
    return choices


def _hex_color(rgb):
    return "#{:02x}{:02x}{:02x}".format(*[int(max(0, min(255, round(float(value))))) for value in rgb])


def annotation_brush(model):
    colors=[_hex_color(color) for _, _, color in annotation_palette(model)]
    return gr.Brush(colors=colors or ["#ffffff"], color_mode="fixed", default_size=18)


def update_annotation_palette(model):
    return gr.update(brush=annotation_brush(model)), render_class_legend_html(model), gr.update(choices=annotation_choices(model), value=None)


def load_annotation_image(files):
    if not files: raise gr.Error("Upload an image in this tab first.")
    path=files[0] if isinstance(files,(list,tuple)) else files
    array=np.asarray(Image.open(path).convert("RGB"))
    return gr.update(value={"background":array,"layers":[],"composite":array})


def clear_annotation_painting(editor):
    if not isinstance(editor, dict) or editor.get("background") is None:
        return gr.update()
    background = editor["background"]
    return gr.update(value={"background": background, "layers": [], "composite": background})


def _painted_layers(layers, size):
    """Yield each editor layer as RGBA at the source image size."""
    for layer in layers:
        a=np.asarray(layer)
        if a is None or not a.size: continue
        if a.ndim==2: a=np.dstack([a,a,a,np.full(a.shape,255,dtype=np.uint8)])
        if a.shape[2]==3: a=np.dstack([a,np.full(a.shape[:2],255,dtype=np.uint8)])
        a=a.astype(np.uint8)
        if (a.shape[1],a.shape[0])!=size: a=np.asarray(Image.fromarray(a).resize(size,Image.Resampling.NEAREST))
        yield a


def _painted_class_ids(layers, model, size):
    """Snap every painted pixel to the nearest class colour of this model."""
    palette=annotation_palette(model)
    ids=np.zeros((size[1],size[0]),dtype=np.uint8)
    if not palette: return ids
    class_ids=np.array([class_id for class_id,_,_ in palette],dtype=np.uint8)
    colors=np.array([color for _,_,color in palette],dtype=np.float32)
    for a in _painted_layers(layers,size):
        painted=a[...,3]>8
        if not painted.any(): continue
        rgb=a[...,:3].astype(np.float32)
        distances=((rgb[...,None,:]-colors[None,None,:,:])**2).sum(axis=-1)
        nearest=distances.argmin(axis=-1)
        ids[painted]=class_ids[nearest[painted]]
    return ids


def _painted_coverage(layers, size):
    coverage=np.zeros((size[1],size[0]),dtype=np.float32)
    for a in _painted_layers(layers,size):
        coverage=np.maximum(coverage,a[...,3].astype(np.float32))
    return coverage


def annotation_reference(mask_path, model, image_size):
    """Annotated area and centre, in image pixels, for occlusion placement."""
    if not mask_path: return None,None
    path=Path(str(mask_path))
    if not path.is_file(): return None,None
    w,h=image_size
    image=Image.open(path).convert("L")
    if image.size!=(w,h): image=image.resize((w,h),Image.Resampling.NEAREST)
    values=np.asarray(image).astype(np.float32)
    if annotation_kind(model)=="grayscale":
        peak=float(values.max())
        support=values>=peak*0.5 if peak>0 else np.zeros(values.shape,dtype=bool)
    else:
        support=values>0
    if not support.any(): return None,None
    yy,xx=np.nonzero(support)
    return int(len(xx)),(float(xx.mean()),float(yy.mean()))


def save_hand_annotation(model, editor, name, feather):
    """Store the hand-drawn ground truth next to the photo it belongs to."""
    if not model: raise gr.Error("Select a model first.")
    if not isinstance(editor,dict) or editor.get("background") is None:
        raise gr.Error("Load an image and paint the ground truth first.")
    base=Image.fromarray(np.asarray(editor["background"]).astype(np.uint8)).convert("RGB")
    layers=editor.get("layers") or []
    kind=annotation_kind(model)
    folder=ANNOTATIONS/f"{model}_{time.strftime('%Y%m%d_%H%M%S')}"
    folder.mkdir(parents=True,exist_ok=True)
    base.save(folder/"input.png")
    if kind=="grayscale":
        coverage=_painted_coverage(layers,base.size)
        if not (coverage>8).any(): raise gr.Error("Nothing painted yet — draw the region on the photo first.")
        soft=Image.fromarray(np.uint8(np.clip(coverage,0,255))).filter(ImageFilter.GaussianBlur(float(feather or 0)))
        soft.save(folder/"heatmap.png")
        Image.fromarray((np.asarray(soft)>8).astype(np.uint8)*255).save(folder/"mask_grayscale.png")
        heat=np.asarray(soft).astype(np.float32)/255.0
        red=np.clip(1.5-np.abs(4*heat-3),0,1); green=np.clip(1.5-np.abs(4*heat-2),0,1); blue=np.clip(1.5-np.abs(4*heat-1),0,1)
        preview=np.uint8(np.asarray(base).astype(np.float32)*(1-(0.65*heat)[:,:,None])+np.stack([red,green,blue],axis=2)*255.0*(0.65*heat)[:,:,None])
        present=[]
        summary=f"soft grayscale · peak {int(np.asarray(soft).max())} · feather {float(feather or 0):g} px"
    else:
        ids=_painted_class_ids(layers,model,base.size)
        if not (ids>0).any(): raise gr.Error("Nothing painted yet — pick a colour and draw on the photo.")
        present=[class_id for class_id,_,_ in annotation_palette(model) if int((ids==class_id).sum())>0]
        colors=np.zeros((ids.shape[0],ids.shape[1],3),dtype=np.uint8)
        for class_id,_,color in annotation_palette(model): colors[ids==class_id]=color
        alpha=(ids>0)[...,None]*0.48
        preview=np.uint8(np.asarray(base).astype(np.float32)*(1-alpha)+colors.astype(np.float32)*alpha)
        Image.fromarray((ids>0).astype(np.uint8)*255).save(folder/"mask_grayscale.png")
        if kind=="instance":
            Image.fromarray((ids>0).astype(np.uint8)*255).save(folder/"mask.png")
            summary="affordance instance mask (Afford-X pale yellow)"
        else:
            Image.fromarray(ids).save(folder/"mask_classes.png")
            summary=", ".join(dict(CLASS_LEGENDS.get(model,[])).get(class_id,str(class_id)) for class_id in present)
    view_path=folder/"annotation_view.png"
    Image.fromarray(preview).save(view_path)
    Image.fromarray(preview).save(folder/"overlay_preview.png")
    mask=annotation_gt_file(folder,model)
    (folder/"annotation.json").write_text(json.dumps({"model":model,"kind":kind,"name":(name or "").strip() or folder.name,"size":list(base.size),"classes_present":present,"feather":float(feather or 0),"gt_file":mask.name},indent=2),encoding="utf-8")
    status=f"Saved {folder.name} · {mask.name} · {summary} · {base.width} × {base.height} px."
    return str(view_path),status,render_class_legend_html(model,present),gr.update(choices=annotation_choices(model),value=str(mask.resolve()))


LIVE_PROCESS=None

def make_live_html():
    if not (PROJECT/"live"/"live_viewer.html").is_file(): return ""
    return f"<iframe src='http://127.0.0.1:8000/?refresh={int(time.time())}' allow='fullscreen; camera; microphone' allowfullscreen style='width:100%;height:790px;border:0;background:#111'></iframe>"


def start_live_service():
    global LIVE_PROCESS
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/info",timeout=1):
            return "Live service ready.",make_live_html(),gr.update(active=False)
    except Exception: pass
    if LIVE_PROCESS is not None and LIVE_PROCESS.poll() is None:
        return "Starting live service and HTTPS tunnel…", "",gr.update(active=True)
    python=PROJECT/".venv"/"Scripts"/"python.exe"
    if not python.is_file(): python=Path(sys.executable)
    log=(RUNS/"live_dashboard.log").open("a",encoding="utf-8")
    flags=getattr(subprocess,"CREATE_NEW_PROCESS_GROUP",0)
    LIVE_PROCESS=subprocess.Popen([str(python),str(PROJECT/"live"/"live_start.py"),"--managed","--model","locate"],cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
    return "Starting live service and HTTPS tunnel…", "",gr.update(active=True)


def check_live_service():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/info",timeout=1):
            return "Live service ready.",make_live_html(),gr.update(active=False)
    except Exception:
        if LIVE_PROCESS is not None and LIVE_PROCESS.poll() is not None:
            return "Live service stopped. Check runs/live_dashboard.log.","",gr.update(active=False)
        return "Starting live service and HTTPS tunnel…", "",gr.update(active=True)


def _stop_live_service():
    """Stop the live service, its HTTPS tunnel and anything still listening on port 8000.

    A stale service (for example from an earlier dashboard session) keeps
    answering on port 8000 even when its tunnel is dead, which makes the QR
    code point to an unreachable page. Killing the whole process tree makes
    the next start create a fresh tunnel and a fresh QR code.
    """
    global LIVE_PROCESS
    pids=set()
    if LIVE_PROCESS is not None and LIVE_PROCESS.poll() is None:
        pids.add(LIVE_PROCESS.pid)
    LIVE_PROCESS=None
    if sys.platform=="win32":
        try:
            listing=subprocess.run(["netstat","-ano","-p","TCP"],capture_output=True,text=True,timeout=10).stdout
            for line in listing.splitlines():
                parts=line.split()
                if len(parts)>=5 and parts[3]=="LISTENING" and parts[1].endswith(":8000") and parts[4].isdigit():
                    pids.add(int(parts[4]))
        except Exception: pass
    for pid in pids:
        if pid==os.getpid(): continue
        try:
            if sys.platform=="win32":
                subprocess.run(["taskkill","/PID",str(pid),"/T","/F"],capture_output=True,timeout=15)
            else:
                os.kill(pid,15)
        except Exception: pass
    # Wait until port 8000 is really free before starting again.
    for _ in range(20):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/api/info",timeout=1).close()
            time.sleep(0.5)
        except Exception:
            break


def restart_live_service():
    _stop_live_service()
    return start_live_service()


# =============================================================================
# Stability curves: score = metric(perturbed) / metric(unperturbed), each model
# against its OWN ground truth (the annotation made for that model).
#   - AffNet, AffKernel, Afford-X: IoU on binarised masks.
#   - LOCATE, OOAL, UAD: SIM on the continuous heatmaps (no binarisation).
# =============================================================================
import csv as _csv

STAB_MODELS = [k for k in MODEL_ORDER if k in MODEL_INPUT]
STAB_CONDITIONS = ("Blur", "Brightness", "Occlusion", "Scale")
STAB_XLABEL = {"Blur": "Blur radius (px)", "Brightness": "Brightness factor (1 = original)",
               "Occlusion": "Occluder area (% of target area)", "Scale": "Zoom (×)"}
STAB_REFERENCE_X = {"Blur": 0.0, "Brightness": 1.0, "Occlusion": 0.0, "Scale": 1.0}
# (perturbation, default strength): 4 conditions per perturbation, editable in the UI
STAB_SLOTS = ([("Blur", v) for v in (3, 5, 8, 12)] + [("Brightness", v) for v in (.8, .6, .45, .3)] +
              [("Occlusion", v) for v in (25, 50, 100, 200)] + [("Scale", v) for v in (1.25, 1.5, 2.0, 3.0)])
_STAB_CLASS_MODELS = ("affnet", "affkernel", "affordx")
# Below this score on the unperturbed image the ratio is meaningless (0.01 -> 0.60 would read as 6000%).
STAB_MIN_REFERENCE_IOU = 0.10
# Grounding models are scored with SIM on the continuous maps, the others with IoU on masks.
_STAB_SIM_MODELS = ("locate", "ooal", "uad")


def stab_metric_name(model):
    return "SIM" if model in _STAB_SIM_MODELS else "IoU"


def stab_sim(pred, gt):
    """SIM (histogram intersection) of two maps, each normalised to sum 1. Same definition as the Results tab."""
    p = np.asarray(pred, dtype=np.float64); q = np.asarray(gt, dtype=np.float64)
    if p.ndim == 3: p = p[..., 0]
    if q.ndim == 3: q = q[..., 0]
    if p.shape != q.shape: p = _resize_array(p, (q.shape[1], q.shape[0]))
    p = np.maximum(p, 0); q = np.maximum(q, 0)
    if p.sum() <= 0 or q.sum() <= 0: return float("nan")
    return float(np.minimum(p / p.sum(), q / q.sum()).sum())


def stab_value(model, pred, gt, rel_thr):
    """SIM for the grounding models, IoU on binarised masks for the others."""
    if model in _STAB_SIM_MODELS: return stab_sim(pred, gt)
    return stab_iou(stab_binarize(pred, model, rel_thr), np.asarray(gt) > 0)


def stab_overlay(out, model):
    """The dashboard's normal mask overlay of one model output, used as thumbnail in the plot."""
    try:
        return str(overlay_path(Path(out), model, draw_legend=False))
    except Exception as e:  # a missing thumbnail must not stop the scoring
        print(f"Stability curves: no thumbnail for {out}: {e}")
        return None


def stab_check_annotation(gt_path, image_path):
    """A saved annotation stores its photo as input.png: refuse it for a different photo."""
    photo = Path(gt_path).parent / "input.png"
    if not photo.is_file() or not (photo.parent / "annotation.json").is_file(): return
    with Image.open(photo) as a, Image.open(image_path) as b:
        same_shape = abs(a.width / a.height - b.width / b.height) < 0.01
        x = np.asarray(a.convert("L").resize((64, 64)), dtype=np.float32)
        y = np.asarray(b.convert("L").resize((64, 64)), dtype=np.float32)
    if not same_shape or float(np.abs(x - y).mean()) > 12:
        raise gr.Error("The selected ground truth was painted on a different photo. Load this image in "
                       "'Ground truth · hand annotation', paint it and save, then run again.")


def stab_binarize(array, model, rel_thr=0.5):
    """Same rule for GT and model output. Masks: class id > 0. Heatmaps: >= rel_thr * peak."""
    a = np.asarray(array)
    if a.ndim == 3: a = a[..., 0]
    a = a.astype(np.float32)
    if model in _STAB_CLASS_MODELS: return a > 0
    peak = float(a.max()) if a.size else 0.0
    return (a >= rel_thr * peak) if peak > 0 else np.zeros(a.shape, dtype=bool)


def stab_iou(pred_bin, gt_bin):
    if pred_bin.shape != gt_bin.shape:
        pred_bin = np.asarray(Image.fromarray(pred_bin.astype(np.uint8) * 255).resize(
            (gt_bin.shape[1], gt_bin.shape[0]), Image.Resampling.NEAREST)) > 0
    union = np.logical_or(pred_bin, gt_bin).sum()
    return float(np.logical_and(pred_bin, gt_bin).sum() / union) if union else float("nan")


def _stab_run_prediction(out, model):
    out = Path(out)
    names = ("mask_classes.png", "classes.png", "mask.png") if model in _STAB_CLASS_MODELS else ("heatmap.png",)
    for name in names:
        if (out / name).is_file(): return _read_reference_array(out / name)
    return None


def _stab_row(model, condition, series, x, pred, gt, rel_thr):
    # The field is still called "iou" so saved state and CSV stay compatible;
    # "metric" says what it really is (IoU or SIM).
    row = {"model": model, "metric": stab_metric_name(model), "condition": condition, "series": series,
           "x": float(x), "iou": stab_value(model, pred, gt, rel_thr)}
    if model in _STAB_SIM_MODELS:
        p = np.asarray(pred); q = np.asarray(gt)
        if p.ndim == 3: p = p[..., 0]
        if q.ndim == 3: q = q[..., 0]
        if p.shape != q.shape: p = _resize_array(p, (q.shape[1], q.shape[0]))
        row["nss"] = _grounding_metrics(p, q)["NSS"]
    return row


STAB_MIN_REFERENCE_NSS = 0.5  # below this the ratio becomes unstable


def stab_nss_scores(records):
    """relative NSS = NSS perturbed / NSS unperturbed * 100% (LOCATE, OOAL, UAD)."""
    rows = [r for r in records if r["model"] in _STAB_SIM_MODELS and "nss" in r]
    reference = {(r["model"], r["condition"], r["series"]): r["nss"]
                 for r in rows if abs(r["x"] - STAB_REFERENCE_X[r["condition"]]) < 1e-9}
    out = []
    for r in rows:
        ref = reference.get((r["model"], r["condition"], r["series"]), float("nan"))
        raw = 100.0 * r["nss"] / ref if ref >= STAB_MIN_REFERENCE_NSS else float("nan")
        out.append({**r, "metric": "NSS", "nss_reference": ref, "score_percent": raw})
    return out


def stab_zoom_only(model, clean, gt_ref, factor, center, rel_thr):
    """Control for Scale: zoom the UNPERTURBED prediction exactly like the ground truth (no new model run).

    Returns its score as % of the unperturbed score: the change caused by cropping and enlarging alone.
    """
    pred = np.asarray(clean)
    if pred.ndim == 3: pred = pred[..., 0]
    h, w = np.asarray(gt_ref).shape[:2]
    nearest = model not in _STAB_SIM_MODELS
    if pred.shape != (h, w): pred = _resize_array(pred, (w, h), nearest=nearest)
    base = stab_value(model, pred, gt_ref, rel_thr)
    if not base >= STAB_MIN_REFERENCE_IOU: return float("nan")
    zoomed = stab_value(model, _zoom_reference(pred, factor, nearest=nearest, center=center),
                        _zoom_reference(gt_ref, factor, nearest=nearest, center=center), rel_thr)
    return 100.0 * zoomed / base


# Interface option, set by the checkbox
STAB_OPTIONS = {"nss": False}


def stab_scores(records):
    """score = metric perturbed / metric unperturbed * 100%, per (model, condition, series).

    score_percent is plotted; score_plot_percent (capped at 100%) is only kept in the CSV.
    """
    reference = {(r["model"], r["condition"], r["series"]): r["iou"]
                 for r in records if abs(r["x"] - STAB_REFERENCE_X[r["condition"]]) < 1e-9}
    out = []
    for r in records:
        ref = reference.get((r["model"], r["condition"], r["series"]))
        ok = ref is not None and ref >= STAB_MIN_REFERENCE_IOU and not np.isnan(r["iou"])
        raw = 100.0 * r["iou"] / ref if ok else float("nan")
        out.append({**r, "iou_reference": ref if ref is not None else float("nan"),
                    "score_percent": raw, "score_plot_percent": min(raw, 100.0) if ok else float("nan")})
    return out


# Paper figure: double-column width, embedded TrueType fonts, colour-blind safe colours and distinct markers.
STAB_RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
           "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42}
STAB_COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#000000", "#56B4E9")  # Okabe-Ito
STAB_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
STAB_PANEL_X = {"Blur": "Blur radius (px)", "Brightness": "Brightness factor", "Occlusion": "Occluder area (% of target area)",
                "Scale": "Zoom factor"}


def stab_plot(scored):
    """Figure of one model: one panel per perturbation, relative score in %, mask overlay above every point.

    Strengths are spaced evenly (original first), so the thumbnails never overlap.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    valid = [r for r in scored if not np.isnan(r["score_percent"])]
    conditions = [c for c in STAB_CONDITIONS if any(r["condition"] == c for r in valid)]
    if not conditions: return None
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in valid)]
    lines = [(m, line) for m in models for line in (None, "SIM", "NSS")
             if any(r["model"] == m and r.get("line") == line for r in valid)]
    cols = 2; rows_n = int(np.ceil(len(conditions) / cols))
    width, plot_h, thumb_h = 7.16, 1.65, 0.42  # inches
    strip = thumb_h * len(models) + 0.04
    block = strip + plot_h + 0.68
    height = block * rows_n + 0.25  # room for the model name
    cache = {}

    def thumbnail(path, max_w):
        if (path, max_w) not in cache:
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB"); im.thumbnail((int(max_w * 300), int((thumb_h - 0.04) * 300)))
                    cache[path, max_w] = np.asarray(im)
            except Exception:
                cache[path, max_w] = None  # run folder was deleted
        return cache[path, max_w]

    with plt.rc_context(STAB_RC):
        fig = plt.figure(figsize=(width, height), dpi=200)
        for index, condition in enumerate(conditions):
            row, col = divmod(index, cols)
            bottom = height - 0.25 - (row + 1) * block + 0.42
            ax = fig.add_axes([(0.55 + col * 3.55) / width, bottom / height, 3.0 / width, plot_h / height])
            reference_x = STAB_REFERENCE_X[condition]
            levels = sorted({r["x"] for r in valid if r["condition"] == condition}, key=lambda x: abs(x - reference_x))
            slot = 3.0 / len(levels)
            lows = []
            for model, line in lines:
                k = ("SIM", "NSS").index(line) if line else STAB_MODELS.index(model)
                colour, marker = STAB_COLOURS[k % len(STAB_COLOURS)], STAB_MARKERS[k % len(STAB_MARKERS)]
                number = models.index(model)
                mine = [r for r in valid if r["model"] == model and r.get("line") == line and r["condition"] == condition]
                at = [i for i, x in enumerate(levels) if any(r["x"] == x for r in mine)]
                if not at: continue
                groups = [[r for r in mine if r["x"] == levels[i]] for i in at]
                mean = np.array([np.mean([r["score_percent"] for r in g]) for g in groups])
                std = np.array([np.std([r["score_percent"] for r in g]) for g in groups])
                lows.extend(mean - std)
                ax.plot(at, mean, marker=marker, ms=4, lw=1.3, color=colour, label=f"Relative {line}" if line else MODEL_NAMES.get(model, model), clip_on=False)
                if np.any(std > 0):
                    ax.fill_between(at, mean - std, mean + std, color=colour, alpha=.15, lw=0)
                # thumbnails of the newest series, first model in the top strip
                if line == "NSS" and any(r.get("line") == "SIM" for r in valid): continue  # same pictures
                y = 1.0 + (0.04 + thumb_h * (len(models) - number - 0.5)) / plot_h
                for i, g in zip(at, groups):
                    paths = [r.get("image") for r in g if r.get("image")]
                    picture = thumbnail(paths[-1], round(slot - 0.06, 3)) if paths else None
                    if picture is None: continue
                    ax.add_artist(AnnotationBbox(OffsetImage(picture, zoom=72 / 300, dpi_cor=True), (i, y),
                                                 xycoords=("data", "axes fraction"), pad=0.0, annotation_clip=False,
                                                 bboxprops={"edgecolor": colour, "linewidth": 1.0}))
            ax.axhline(100.0, color="#888", lw=0.6, ls="--", zorder=0)
            ax.set_xlim(-0.5, len(levels) - 0.5)
            ax.set_xticks(range(len(levels)), ["orig." if x == reference_x else f"{x:g}" for x in levels])
            scores = [r["score_percent"] for r in valid]
            ax.set_ylim(min(0.0, min(scores) * 1.05), max(110.0, max(scores) * 1.05))  # same axis in every panel
            if index == 0: ax.legend(frameon=False, fontsize=7, loc="lower left")
            ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.25, lw=0.5)
            ax.set_title(f"({'abcd'[index]}) {condition}", pad=strip * 72 + 4, fontsize=9, fontweight="bold")
            ax.set_xlabel(STAB_PANEL_X[condition])
            if col == 0:
                names = {r.get("metric") or stab_metric_name(r["model"]) for r in valid}
                ax.set_ylabel(f"Relative {names.pop()} (%)" if len(names) == 1 else "Relative to unperturbed (%)")
        fig.suptitle(", ".join(MODEL_NAMES.get(m, m) for m in models), y=1 - 0.04 / height, va="top", fontsize=10, fontweight="bold")
        plt.close(fig)
    return fig


def _stab_render(records, notes, folder):
    scored = stab_scores(records)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    fields = ["model", "metric", "condition", "series", "x", "iou", "iou_reference", "score_percent", "score_plot_percent", "zoom_only_percent"]
    csv_path = folder / "stability_scores.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = _csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for r in scored:
            row = {k: r.get(k) for k in fields}
            if not row["metric"]: row["metric"] = stab_metric_name(r["model"])  # points saved before SIM was added
            writer.writerow(row)
    files, images = [str(csv_path)], {}
    nss_scored = stab_nss_scores(records)
    if nss_scored:
        nss_path = folder / "stability_scores_nss.csv"
        with open(nss_path, "w", newline="", encoding="utf-8") as handle:
            writer = _csv.DictWriter(handle, extrasaction="ignore", fieldnames=[
                "model", "condition", "series", "x", "nss", "nss_reference", "score_percent"])
            writer.writeheader(); writer.writerows(nss_scored)
        files.append(str(nss_path))
    figures = [("IoU", [r for r in scored if r["model"] not in _STAB_SIM_MODELS])]
    figures += [(m, [{**r, "metric": line, "line": line} for line, source in (("SIM", scored), ("NSS", nss_scored if STAB_OPTIONS["nss"] else []))
                     for r in source if r["model"] == m]) for m in _STAB_SIM_MODELS]
    for model, rows in figures:
        fig = stab_plot(rows)
        if fig is None: continue
        import matplotlib.pyplot as plt
        with plt.rc_context(STAB_RC):
            for suffix in ("pdf", "png"):
                path = folder / f"stability_{model}.{suffix}"
                fig.savefig(path, dpi=300)
                files.append(str(path))
        images[model] = str(folder / f"stability_{model}.png")
    shown = [f"{MODEL_NAMES.get(m, m)}: {', '.join(sorted({r['series'] for r in records if r['model'] == m}))}"
             for m in MODEL_ORDER if any(r["model"] == m for r in records)]
    status = f"**In plot** — {' | '.join(shown)}\n\nSaved to {folder}"
    over = [f"{MODEL_NAMES.get(r['model'], r['model'])} · {r['series']} · {r['condition']} {r['x']:g}: {r['score_percent']:.1f}%"
            for r in scored if r["score_percent"] > 100.0 + 1e-6]
    if over:
        status += ("\n\nMeasured above 100% (the perturbed output matched the ground truth "
                   "better than the unperturbed one):\n" + "\n".join(f"- {line}" for line in over[:12]))
        if len(over) > 12: status += f"\n- … {len(over) - 12} more in the CSV"
    references = {(r["model"], r["series"]): r["iou_reference"] for r in scored if not np.isnan(r["iou_reference"])}
    if references:
        status += "\n\n**Score on the unperturbed image**"
        for (m, name), value in sorted(references.items()):
            shown_value = f"{value:.3f}" if m in _STAB_SIM_MODELS else f"{value:.1%}"
            low = "" if value >= STAB_MIN_REFERENCE_IOU else (
                f" — below {STAB_MIN_REFERENCE_IOU:.2f}: no relative score, left out of the plot")
            status += f"\n- {MODEL_NAMES.get(m, m)} · {name} ({stab_metric_name(m)}): {shown_value}{low}"
    bases = {(r["model"], r["series"]): r["nss_reference"] for r in nss_scored}
    if bases:
        status += f"\n\n**NSS on the unperturbed image** (minimum {STAB_MIN_REFERENCE_NSS} for a relative score)"
        for (m, name), value in sorted(bases.items()):
            status += f"\n- {MODEL_NAMES.get(m, m)} · {name}: {value:.3f}"
    zoom = [r for r in scored if r["condition"] == "Scale" and not np.isnan(r.get("zoom_only_percent", float("nan")))]
    if zoom:
        status += "\n\n**Scale control** — model on zoomed photo vs. old output only zoomed (both % of unperturbed)"
        for r in sorted(zoom, key=lambda r: (r["model"], r["series"], r["x"])):
            status += (f"\n- {MODEL_NAMES.get(r['model'], r['model'])} · {r['series']} · {r['x']:g}×: "
                       f"model {r['score_percent']:.1f}% · zoom only {r['zoom_only_percent']:.1f}%")
    if notes: status += "\n\n" + "\n".join(f"- {n}" for n in notes[:12])
    return images, status, files


# Results are kept on disk, so they survive a crash or restart of the dashboard.
STAB_STATE_FILE = RUNS / "stability_curves" / "plot_state.json"


def stab_load_records():
    """Saved plot points. Without a state file yet, take over the newest scores CSV of an earlier run."""
    try:
        if STAB_STATE_FILE.is_file():
            return json.loads(STAB_STATE_FILE.read_text(encoding="utf-8"))
        files = sorted(STAB_STATE_FILE.parent.glob("*/stability_scores.csv"), key=lambda p: p.stat().st_mtime)
        if not files: return []
        with open(files[-1], newline="", encoding="utf-8") as handle:
            return [{"model": r["model"], "condition": r["condition"], "series": r["series"],
                     "x": float(r["x"]), "iou": float(r["iou"])} for r in _csv.DictReader(handle)]
    except Exception as e:
        print(f"Stability curves: could not read saved results: {e}")
        if STAB_STATE_FILE.is_file():  # keep the unreadable file instead of overwriting it
            os.replace(STAB_STATE_FILE, STAB_STATE_FILE.with_name(f"plot_state_unreadable_{int(time.time())}.json"))
        return []


def stab_save_records(records):
    """Write to a temporary file first, so a crash while saving cannot damage the saved results."""
    STAB_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STAB_STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(records), encoding="utf-8")
    os.replace(temporary, STAB_STATE_FILE)


def stab_checkpoint(points):
    """Save points while a run is still busy; other saved points stay untouched."""
    key = lambda r: (r["model"], r["series"], r["condition"], r["x"])
    fresh = {key(r) for r in points}
    stab_save_records([r for r in stab_load_records() if key(r) not in fresh] + points)


def stab_restore():
    """Redraw the saved results when the page is opened."""
    records = stab_load_records()
    if not records: return None, "No saved results yet.", None, []
    fig, status, csv_path = _stab_render(records, [], STAB_STATE_FILE.parent / f"restored_{time.time_ns()}")
    return fig, "Saved results restored.\n\n" + status, csv_path, records


def stab_add_series(model, series, base_file, selected, typed, thr, rel_thr, gt_choice, gt_upload, state, *slots):
    """Run ONE model on one photo and add it to the plot; other models already in the plot stay.

    slots = [strength_1, image_1, strength_2, image_2, ...] in STAB_SLOTS order. An empty
    image slot is generated from the unperturbed photo; an uploaded image is used as-is
    (its strength only labels the x-axis).
    """
    if not model: raise gr.Error("Select a model.")
    if not base_file: raise gr.Error("Upload the unperturbed photo.")
    gt_path = gt_upload or gt_choice
    if not gt_path: raise gr.Error("Pick a saved annotation or upload a ground truth for this model.")
    name = MODEL_NAMES.get(model, model)
    prompt = str(_chosen_prompt(model, selected, typed) or "").strip() or None
    if MODEL_INPUT.get(model) and not prompt: raise gr.Error(f"{name}: fill in the affordance / task / prompt.")
    state = stab_load_records()
    series = (series or "").strip() or f"photo_{len({r['series'] for r in state if r['model'] == model}) + 1}"
    rel_thr = float(rel_thr)
    src = Image.open(base_file).convert("RGB")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in series)
    work = RUNS / "stability_curves" / f"{time.strftime('%Y%m%d_%H%M%S')}_{model}_{safe}"
    pairs = [(slots[i], slots[i + 1]) for i in range(0, len(slots), 2)]
    new, notes = [], []
    stab_check_annotation(gt_path, base_file)
    try:
        gt_raw = _read_reference_array(gt_path, class_text=str(gt_path).lower().endswith(".txt"))
        if gt_raw.shape[:2] != (src.height, src.width):
            gt_raw = _resize_array(gt_raw, src.size, nearest=(model not in _STAB_SIM_MODELS))  # soft maps: bilinear
        gt_bin = stab_binarize(gt_raw, model, rel_thr).astype(np.uint8)
        if not gt_bin.any(): raise RuntimeError("ground truth is empty after binarisation")
        # What the score is computed against: the soft map for SIM models, the binary mask for IoU models.
        # gt_bin is still used for the occluder area and centre.
        gt_ref = gt_raw.astype(np.float32) if model in _STAB_SIM_MODELS else gt_bin
        yy, xx = np.nonzero(gt_bin)
        area, center = int(len(xx)), (float(np.median(xx)), float(np.median(yy)))
        out, _ = run_one(model, base_file, prompt, float(thr), 1, 0, output_dir=work / "reference")
        clean = _stab_run_prediction(out, model)
        if clean is None: raise RuntimeError("no mask/heatmap from the worker")
        clean_view = stab_overlay(out, model)
        metric = stab_metric_name(model)
        clean_iou = stab_value(model, clean, gt_ref, rel_thr)
        if not clean_iou >= STAB_MIN_REFERENCE_IOU:
            raise RuntimeError(f"{metric} on the unperturbed image is only {clean_iou:.3f} (minimum {STAB_MIN_REFERENCE_IOU:.2f}), "
                               "so a relative score would be meaningless. Check that the ground truth is painted on the right "
                               "region, and the model threshold and affordance. "
                               f"Model output: {clean_view}")
        for kind in STAB_CONDITIONS:
            new.append({**_stab_row(model, kind, series, STAB_REFERENCE_X[kind], clean, gt_ref, rel_thr), "image": clean_view})
        stab_checkpoint(new)
    except Exception as e:
        raise gr.Error(f"{name} · reference: {str(e)[:600]}")
    for n, ((kind, _), (x, image)) in enumerate(zip(STAB_SLOTS, pairs)):
        if x is None: continue
        try:
            slot_dir = work / f"{kind.lower()}_{n}"; slot_dir.mkdir(parents=True, exist_ok=True)
            if image:
                image_path = image
            else:
                altered = perturb(src, kind, float(x), 0.5, 0.5,
                                  center=(center if kind in ("Occlusion", "Scale") else None),
                                  target_area=(area if kind == "Occlusion" else None))
                image_path = str(slot_dir / "input.png"); altered.save(image_path)
            out, _ = run_one(model, image_path, prompt, float(thr), 1, 0, output_dir=slot_dir / "output")
            pred = _stab_run_prediction(out, model)
            if pred is None: raise RuntimeError("no mask/heatmap from the worker")
            gt = _zoom_reference(gt_ref, float(x), nearest=(model not in _STAB_SIM_MODELS), center=center) if kind == "Scale" else gt_ref
            view = stab_overlay(out, model)
            row = {**_stab_row(model, kind, series, x, pred, gt, rel_thr), "image": view}
            if kind == "Scale": row["zoom_only_percent"] = stab_zoom_only(model, clean, gt_ref, float(x), center, rel_thr)
            new.append(row)
            stab_checkpoint(new)
        except Exception as e:
            notes.append(f"{name} · {kind} {x}: {str(e)[:200]}")
    # re-running the same model + series name replaces only those points
    records = [r for r in stab_load_records() if not (r["series"] == series and r["model"] == model)] + new
    stab_save_records(records)
    fig, status, csv_path = _stab_render(records, notes, work)
    return fig, status, csv_path, records


def stab_remove_model(model, state):
    records = [r for r in stab_load_records() if r["model"] != model]
    stab_save_records(records)
    if not records: return None, "Plot is empty.", None, []
    fig, status, csv_path = _stab_render(records, [], RUNS / "stability_curves" / f"{time.strftime('%Y%m%d_%H%M%S')}_removed_{model}")
    return fig, status, csv_path, records


def stab_clear():
    note = "All series cleared."
    records = stab_load_records()
    if records:  # keep a copy in case the button was pressed by mistake
        backup = STAB_STATE_FILE.with_name(f"plot_state_backup_{time.strftime('%Y%m%d_%H%M%S')}.json")
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_text(json.dumps(records), encoding="utf-8")
        note += f" Backup: {backup}"
    stab_save_records([])
    return None, note, None, []


def stab_show(result):
    """(images per model, status, files, ...) -> one plot component per model, hidden when it has no data."""
    images = result[0] or {}
    plots = [gr.update(value=images.get(k), visible=k in images) for k in ("IoU", *_STAB_SIM_MODELS)]
    return (*plots, *result[1:])


def stab_run_auto(model, files, selected, typed, thr, gt_choice):
    """Tab A: generate and run 4 strengths of every perturbation on the first image and add it to the plot."""
    if not files: raise gr.Error("Upload an image first.")
    if not gt_choice:
        raise gr.Error("The curves need a ground truth: open 'Ground truth · hand annotation', paint and save it "
                       "(or pick a saved one) for the first uploaded image.")
    image = files[0]
    slots = [value for _, strength in STAB_SLOTS for value in (strength, None)]  # None = generate automatically
    fig, status, csv_path, _ = stab_add_series(model, Path(image).stem, image, selected, typed, thr, 0.5,
                                               gt_choice, None, None, *slots)
    if len(files) > 1:
        status += ("\n\nOnly the first image was used, because the ground truth belongs to one image. "
                   "Run the other images one at a time, each with its own ground truth.")
    return fig, status, csv_path


import statistics as _statistics
from collections import Counter as _Counter


def perf_dataset_headers():
    return [*performance_headers(), "Images ok / failed"]


def _perf_prompt(model, selected, typed):
    """Prompt for a model. For latency/VRAM/FLOPs the content does not matter,
    but the worker needs a valid value."""
    kind = MODEL_INPUT.get(model)
    if kind is None:
        return None
    chosen = typed if kind == "text" else selected
    if str(chosen or "").strip():
        return chosen
    if kind == "text":
        return "region to hold the object"
    options = labels(model)
    if kind == "label":
        # LOCATE/OOAL only accept classes of the checkpoint's Seen/Unseen list:
        # take a class that exists in both lists.
        both = [x for x in labels(model, "Seen") if x in set(labels(model, "Unseen"))]
        options = both or options
    return options[0] if options else None


def _perf_aggregate(model, results, failed):
    """One table row from the per-image results of one model.

    Median latency : median of the per-image median (model-only, standardised)
    Throughput     : mean of the per-image throughput
    Peak VRAM      : maximum over all images
    FLOPs          : mean (depends on image size for some models)
    Parameters     : constant per model
    """
    def values(key):
        return [float(r[key]) for r in results if r.get(key) is not None]

    latency, fps, vram = values("ms_median"), values("fps"), values("vram_peak_mb")
    flops, params = values("flops_g"), values("params_m")

    shapes = [tuple(r["input_hw"]) for r in results if r.get("input_hw") and len(r["input_hw"]) == 2]
    if shapes:
        (h, w), _ = _Counter(shapes).most_common(1)[0]
        size = f"{w} × {h}" + ("  (varies)" if len(set(shapes)) > 1 else "")
    else:
        size = "-"

    scopes = {r.get("latency_scope") for r in results if r.get("latency_scope")}
    scope = scopes.pop() if len(scopes) == 1 else ("Mixed" if scopes else "Model-only")

    first = results[0] if results else {}
    return [
        MODEL_NAMES.get(model, model),
        first.get("gpu_name", "-"),
        str(first.get("precision", "-")).upper(),
        size,
        fnum(params[0], 1) if params else "-",
        fnum(_statistics.mean(flops), 1) if flops else "-",
        fnum(max(vram), 0) if vram else "-",
        fnum(_statistics.median(latency), 1) if latency else "-",
        scope,
        fnum(_statistics.mean(fps), 1) if fps else "-",
        f"{len(results)} / {failed}",
    ]


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect_dataset_images(files, folder_files, folder_path, limit):
    """Merge the three ways to hand in a dataset and return (paths, found).

    files         : gr.File, multiple files (drag many at once)
    folder_files  : gr.File, a whole folder uploaded from the browser
    folder_path   : a folder on THIS computer (the dashboard runs locally), read
                    recursively, nothing is uploaded: best for 100+ images
    limit         : 0 = all, otherwise an evenly spaced subset of that size
    """
    paths = []
    for group in (files, folder_files):
        if group is None:
            continue
        if isinstance(group, (str, Path)) or hasattr(group, "name") and not isinstance(group, (list, tuple)):
            group = [group]  # a single file instead of a list
        for item in group:
            paths.append(str(getattr(item, "name", item)))

    text = str(folder_path or "").strip().strip('"').strip("'")
    if text:
        root = Path(text).expanduser()
        if not root.is_dir():
            raise gr.Error(f"Folder not found: {root}")
        paths += [str(p) for p in sorted(root.rglob("*")) if p.is_file()]

    unique, seen = [], set()
    for path in paths:
        if Path(path).suffix.lower() not in IMAGE_EXTS:
            continue
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)

    found = len(unique)
    if not unique:
        raise gr.Error("No images found. Upload files, upload a folder, or type a folder path.")

    limit = int(limit or 0)
    if limit and found > limit:
        unique = [unique[int(i * found / limit)] for i in range(limit)]

    return unique, found


def dataset_count_label(files, folder_files, folder_path, limit):
    """Live feedback under the upload widgets: how many images will actually be processed."""
    try:
        images, found = collect_dataset_images(files, folder_files, folder_path, limit)
    except gr.Error as error:
        return f"⚠️ {getattr(error, 'message', str(error))}"
    except Exception as error:
        return f"⚠️ {error}"
    used = len(images)
    note = f" (evenly spaced subset of {found})" if used != found else ""
    return f"**{used} image(s) ready{note}.** First: `{Path(images[0]).name}` · last: `{Path(images[-1]).name}`"


def _fmt_seconds(seconds):
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {secs:02d}s"


def _perf_dataset_core(models, images, found, selected, typed, thr, runs, warmup):
    """Generator: yields (table, status, csv files) after every image."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = RUNS / "dataset_perf" / stamp
    root.mkdir(parents=True, exist_ok=True)

    table, detail_rows, errors, notes = [], [], [], []
    total = len(models) * len(images)
    done = 0
    started = time.time()
    head = f"{len(images)} image(s)" + (f" (evenly spaced from {found})" if found != len(images) else "")

    for model in models:
        prompt = _perf_prompt(model, selected, typed)
        results, failed = [], 0
        for index, file in enumerate(images):
            elapsed = time.time() - started
            eta = f" · ETA {_fmt_seconds(elapsed / done * (total - done))}" if done else ""
            yield table, (f"{head} · {MODEL_NAMES.get(model, model)} · image {index + 1}/{len(images)} "
                          f"({done + 1}/{total} total) · elapsed {_fmt_seconds(elapsed)}{eta}"), None
            done += 1
            try:
                _, res = run_one(model, file, prompt, thr, int(runs), int(warmup),
                                 output_dir=root / model / f"img_{index:03d}",
                                 standardized=True)
                if res.get("ms_median") is None:
                    raise RuntimeError("worker returned no timing stats")
                results.append(res)
                detail_rows.append({
                    "model": model, "image": Path(file).name,
                    "input_hw": res.get("input_hw"),
                    "ms_median": res.get("ms_median"), "e2e_ms_median": res.get("e2e_ms_median"),
                    "fps": res.get("fps"), "vram_peak_mb": res.get("vram_peak_mb"),
                    "flops_g": res.get("flops_g"), "params_m": res.get("params_m"),
                    "latency_scope": res.get("latency_scope"), "hook_tier": res.get("hook_tier"),
                    "silent_runs": res.get("silent_runs"),
                })
            except Exception as error:  # one failed image does not stop the rest
                failed += 1
                errors.append(f"{MODEL_NAMES.get(model, model)} · {Path(file).name}: {str(error)[-200:]}")
        if results:
            table.append(_perf_aggregate(model, results, failed))
            weak = sum(1 for r in results if not r.get("hook_tier"))
            if weak:
                notes.append(f"{MODEL_NAMES.get(model, model)}: model hooks did not fire on {weak} image(s); "
                             f"those latencies are end-to-end, not model-only.")
        else:
            table.append([MODEL_NAMES.get(model, model), "-", "-", "-", "-", "-", "-", "-", "-", "-", f"0 / {failed}"])
        yield table, f"{MODEL_NAMES.get(model, model)} done.", None

    import csv
    summary_path = root / "dataset_perf_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(perf_dataset_headers())
        writer.writerows(table)
    detail_path = root / "dataset_perf_per_image.csv"
    with open(detail_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "image", "input_hw", "ms_median", "e2e_ms_median",
                                                    "fps", "vram_peak_mb", "flops_g", "params_m",
                                                    "latency_scope", "hook_tier", "silent_runs"])
        writer.writeheader()
        writer.writerows(detail_rows)

    status = f"Done · {head} · {_fmt_seconds(time.time() - started)} · saved to {root}"
    if notes:
        status += "\n\n" + "\n".join(f"- {n}" for n in notes)
    if errors:
        status += f"\n\nFailures ({len(errors)}, first 8):\n" + "\n".join(f"- {e}" for e in errors[:8])
    yield table, status, [str(summary_path), str(detail_path)]


def perf_dataset_selected(model, files, folder_files, folder_path, limit, selected, typed, thr, runs, warmup):
    if not model:
        raise gr.Error("Select a model.")
    images, found = collect_dataset_images(files, folder_files, folder_path, limit)
    yield from _perf_dataset_core([model], images, found, selected, typed, thr, runs, warmup)


def perf_dataset_all(files, folder_files, folder_path, limit, selected, typed, thr, runs, warmup):
    # All models with a default prompt (a class both lists know, a fixed UAD text, the first COCO task).
    images, found = collect_dataset_images(files, folder_files, folder_path, limit)
    models = [k for k in MODEL_ORDER if k in MODEL_INPUT]
    yield from _perf_dataset_core(models, images, found, None, None, thr, runs, warmup)


def dataset_inference(model, files, folder_files, folder_path, limit, selected, typed, thr, repeats, warmup):
    """Single-image tab, now for a whole dataset: one model over many images.

    Yields (gallery, table, status) after every image, so the overlays appear
    while it runs. The Stop button cancels it between images.
    """
    if not model:
        raise gr.Error("Select a model.")
    images, found = collect_dataset_images(files, folder_files, folder_path, limit)
    prompt = _perf_prompt(model, selected, typed)  # same prompt/affordance/task for every image
    root = RUNS / f"custom_{model}_dataset_{time.strftime('%Y%m%d_%H%M%S')}"
    root.mkdir(parents=True, exist_ok=True)

    gallery, results, rows, errors, failed = [], [], [], [], 0
    started = time.time()
    head = f"{len(images)} image(s)" + (f" (evenly spaced from {found})" if found != len(images) else "")

    for index, file in enumerate(images):
        elapsed = time.time() - started
        eta = f" · ETA {_fmt_seconds(elapsed / index * (len(images) - index))}" if index else ""
        table = [_perf_aggregate(model, results, failed)] if results else []
        yield gallery, table, (f"{head} · image {index + 1}/{len(images)} · {Path(file).name} · "
                               f"elapsed {_fmt_seconds(elapsed)}{eta}")
        try:
            out, res = run_one(model, file, prompt, thr, int(repeats), int(warmup),
                               output_dir=root / f"img_{index:04d}", standardized=True)
            results.append(res)
            gallery.append((str(overlay_path(out, model)), Path(file).name))
            rows.append({"image": Path(file).name, "input_hw": res.get("input_hw"),
                         "ms_median": res.get("ms_median"), "fps": res.get("fps"),
                         "vram_peak_mb": res.get("vram_peak_mb"), "flops_g": res.get("flops_g")})
        except Exception as error:  # one failed image does not stop the rest
            failed += 1
            errors.append(f"{Path(file).name}: {str(error)[-200:]}")

    import csv
    with open(root / "per_image.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "input_hw", "ms_median", "fps", "vram_peak_mb", "flops_g"])
        writer.writeheader(); writer.writerows(rows)

    table = [_perf_aggregate(model, results, failed)] if results else []
    status = f"Done · {head} · {_fmt_seconds(time.time() - started)} · saved to {root}"
    if prompt:
        status += f" · Prompt/affordance/task: {prompt}"
    if errors:
        status += f"\n\nFailures ({len(errors)}, first 8):\n" + "\n".join(f"- {e}" for e in errors[:8])
    yield gallery, table, status


STYLE="""
body,.gradio-container{background:#101113!important;color:#f4f4f5!important}
.gradio-container{max-width:none!important}
.tabs .tab-nav button{color:#f4f4f5!important;border-color:#414247!important}
.tabs .tab-nav button.selected{color:#ff6a00!important;border-bottom:3px solid #ff6a00!important}
button{background:#292a2e;border-color:#414247;color:#f4f4f5!important}
button.primary,.primary button{background:#f2640a!important;border-color:#f2640a!important;color:white!important}
button:hover{background:#37383d!important}
.tabs .tab-nav button.selected{background:transparent!important}
[data-testid="accordion"]>button{background:#202125!important}
input,textarea,[data-testid="dropdown"]{background:#242528!important;color:#f4f4f5!important}
[data-testid="block-label"]{color:#e4e4e7!important}
button.primary,.primary button{background:#50515a!important;border-color:#62636b!important;color:white!important}
"""


with gr.Blocks(title="Affordance Benchmark", fill_width=True) as demo:
    gr.Markdown("# Affordance Benchmark\nCompare published affordance models on their datasets, or try your own images.")
    with gr.Tabs():
        with gr.Tab("Models"):
            model_table=gr.Dataframe(headers=["Model","Task","Dataset","Weights"], value=[[MODEL_NAMES[k],MODEL_TASK[k],MODEL_DATA[k],"Available"] for k in MODEL_ORDER if k in MODEL_INPUT], interactive=False)
        with gr.Tab("Run"):
            with gr.Tabs():
                with gr.Tab("Live demo"):
                    with gr.Row():
                        gr.Markdown("### Live demo")
                        live_restart=gr.Button("Restart demo",variant="primary")
                    live_status=gr.Markdown("Starting live service…")
                    live_frame=gr.HTML()
                    live_timer=gr.Timer(value=2,active=True)
                    live_timer.tick(check_live_service,None,[live_status,live_frame,live_timer],queue=False)
                    live_restart.click(restart_live_service,None,[live_status,live_frame,live_timer])
                    demo.load(start_live_service,None,[live_status,live_frame,live_timer],queue=False,js="""() => {
                        if (window.__affordanceMatrixCopyBound) return;
                        window.__affordanceMatrixCopyBound = true;
                        document.addEventListener('click', async (event) => {
                            const button = event.target.closest('[data-copy-matrix]');
                            if (!button) return;
                            const content = button.parentElement.querySelector('.matrix-copy-content');
                            if (!content) return;
                            const html = '<div style=\"background:#f5f6f8;color:#202124;padding:10px;font-family:Arial,sans-serif\">' + content.innerHTML + '</div>';
                            const plain = content.innerText;
                            try {
                                if (navigator.clipboard && navigator.clipboard.write && window.ClipboardItem) {
                                    await navigator.clipboard.write([new ClipboardItem({
                                        'text/html': new Blob([html], {type:'text/html'}),
                                        'text/plain': new Blob([plain], {type:'text/plain'})
                                    })]);
                                } else {
                                    const area = document.createElement('textarea');
                                    area.value = plain; document.body.appendChild(area); area.select();
                                    document.execCommand('copy'); area.remove();
                                }
                                const old = button.innerText; button.innerText = 'Copied';
                                setTimeout(() => button.innerText = old, 1400);
                            } catch (_) {
                                button.innerText = 'Copy failed';
                                setTimeout(() => button.innerText = 'Copy whole table', 1800);
                            }
                        });
                    }""")
                with gr.Tab("Custom images"):
                    with gr.Tabs():
                        with gr.Tab("Single-image inference"):
                            model=gr.Dropdown(choices=pick_model_options(),label="Model",value=(pick_model_options()[0][1] if pick_model_options() else None))
                            gr.Markdown("Upload **one image or a whole dataset**. Three ways: select / drag many files, upload a folder, or type a folder path on this computer (read directly, best for 100+ images). All sources are combined.")
                            ifiles=gr.File(file_count="multiple",file_types=["image"],type="filepath",label="Input images (one or many; select or drag a whole set)")
                            with gr.Row():
                                idir=gr.File(file_count="directory",type="filepath",label="Or upload a whole folder")
                                with gr.Column():
                                    ifolder=gr.Textbox(label="Or folder path on this computer (read directly, nothing is uploaded)",placeholder=r"C:\Users\wardk\Downloads\knife\test")
                                    ilimit=gr.Number(value=0,precision=0,minimum=0,label="Max images (0 = all; otherwise an evenly spaced subset)")
                            icount=gr.Markdown("No images selected yet.")
                            with gr.Row():
                                prompt=gr.Dropdown(label="Affordance / task",visible=False,allow_custom_value=True,filterable=True)
                                freeprompt=gr.Textbox(label="Prompt",visible=False,placeholder="Describe the intended action")
                            model.change(set_prompt_controls,model,[prompt,freeprompt])
                            with gr.Row():
                                threshold=gr.Slider(0.05,0.95,value=0.5,step=0.01,label="Threshold")
                                repeats=gr.Slider(1,50,value=1,step=1,label="Repeated runs")
                                warmup=gr.Slider(0,10,value=0,step=1,label="Warm-up")
                            with gr.Row():
                                infer=gr.Button("Run inference",variant="primary")
                                istop=gr.Button("Stop",variant="stop")
                            infer_status=gr.Markdown()
                            pred=gr.Gallery(label="Prediction overlays",columns=3,height=520,object_fit="contain")
                            infodata=gr.Dataframe(headers=perf_dataset_headers(),label="Computer performance (aggregated over all images)",interactive=False)
                            for _source in (ifiles,idir):
                                _source.change(dataset_count_label,[ifiles,idir,ifolder,ilimit],icount,queue=False)
                            ifolder.change(dataset_count_label,[ifiles,idir,ifolder,ilimit],icount,queue=False)
                            ilimit.change(dataset_count_label,[ifiles,idir,ifolder,ilimit],icount,queue=False)
                            infer_event=infer.click(dataset_inference,[model,ifiles,idir,ifolder,ilimit,prompt,freeprompt,threshold,repeats,warmup],[pred,infodata,infer_status])
                            istop.click(None,None,None,cancels=[infer_event])
                        with gr.Tab("A · Perturbation stability"):
                            amodel=gr.Dropdown(choices=pick_model_options(),label="Model",value="affnet")
                            afiles=gr.File(file_count="multiple",file_types=["image"],label="Choose up to six source images",type="filepath")
                            with gr.Row():
                                aprompt=gr.Dropdown(label="Affordance / task",visible=False,allow_custom_value=True,filterable=True)
                                aprompt_text=gr.Textbox(label="Prompt",visible=False,placeholder="Describe the intended action")
                            with gr.Accordion("Perturbation conditions",open=False):
                                with gr.Row():
                                    b1=gr.Number(value=3,label="Blur condition 1 · radius (px)"); b2=gr.Number(value=8,label="Blur condition 2 · radius (px)")
                                    d1=gr.Number(value=.6,label="Brightness condition 1 · factor"); d2=gr.Number(value=.3,label="Brightness condition 2 · factor")
                                with gr.Row():
                                    o1=gr.Number(value=25,label="Occlusion condition 1 · target coverage (%)"); o2=gr.Number(value=50,label="Occlusion condition 2 · target coverage (%)")
                                    s1=gr.Number(value=1.5,label="Scale condition 1 · zoom (×)"); s2=gr.Number(value=2.0,label="Scale condition 2 · zoom (×)")
                                with gr.Row(): ox=gr.Slider(0,1,value=.5,label="Occlusion horizontal position"); oy=gr.Slider(0,1,value=.5,label="Occlusion vertical position")
                            with gr.Accordion("Ground truth · hand annotation",open=False):
                                gr.Markdown("Draw the ground truth for the image you run. AffNet and AffKernel use their affordance colours, Afford-X its pale-yellow instance colour, and LOCATE / OOAL / UAD a soft grayscale region. The occlusion condition is centred on this region and covers the chosen percentage of it.")
                                an_editor=gr.ImageEditor(label="Paint the ground truth",type="numpy",layers=True,brush=annotation_brush("affnet"),height=460)
                                an_legend=gr.HTML(value=render_class_legend_html("affnet"))
                                with gr.Row():
                                    an_load=gr.Button("Load first uploaded image",variant="secondary")
                                    an_clear=gr.Button("Clear painting",variant="secondary")
                                    an_save=gr.Button("Save ground truth",variant="primary")
                                with gr.Row():
                                    an_name=gr.Textbox(label="Annotation name (optional)",placeholder="e.g. cup_002062")
                                    an_feather=gr.Slider(0,60,value=15,step=1,label="Feather for grayscale ground truth (px)")
                                an_gt=gr.Dropdown(choices=annotation_choices("affnet"),label="Ground truth used by the run",value=None)
                                an_status=gr.Markdown()
                                an_preview=gr.Image(type="filepath",label="Saved ground truth preview",height=260)
                            athr=gr.Slider(.05,.95,value=.5,step=.01,label="Threshold")
                            apreview_button=gr.Button("Preview perturbations",variant="secondary"); apreview=gr.HTML(label="Perturbation preview")
                            apreview_button.click(perturbation_preview,[amodel,afiles,b1,b2,d1,d2,o1,o2,s1,s2,ox,oy,an_gt],apreview)
                            arun=gr.Button("Run perturbation matrix",variant="primary")
                            initial_a_matrix,initial_a_status=load_saved_perturbation_matrix("affnet")
                            astatus=gr.Markdown(initial_a_status); amatrix=gr.HTML(value=initial_a_matrix)
                            asavedrun=gr.Button("Run saved Results example",variant="secondary")
                            asavedrun.click(run_saved_reference_matrix,[amodel,athr,b1,b2,d1,d2,o1,o2,s1,s2,ox,oy],[amatrix,astatus])
                            with gr.Accordion("Computer metrics · small dataset",open=False):
                                gr.Markdown("Measure only the computer metrics (peak VRAM, median latency, mean throughput, FLOPs, parameters) over a set of images. "
                                            "One standardised method for every model (model-only GPU time, CUDA events), outside the workers. "
                                            "Table: median of per-image median latency, mean of per-image throughput, maximum peak VRAM, mean FLOPs. No ground truth needed. "
                                            "'All models' uses a default prompt per model. Every image starts its own worker process (the model is loaded each time), "
                                            "so a long run takes a while: the status line shows elapsed time and ETA. For 100+ images use the folder path.")
                                pfiles=gr.File(file_count="multiple",file_types=["image"],type="filepath",label="Dataset images (select or drag many files)")
                                with gr.Row():
                                    pdir=gr.File(file_count="directory",type="filepath",label="Or upload a whole folder")
                                    with gr.Column():
                                        pfolder=gr.Textbox(label="Or folder path on this computer (read directly, nothing is uploaded)",placeholder=r"C:\Users\you\Downloads\my_dataset")
                                        plimit=gr.Number(value=0,precision=0,minimum=0,label="Max images (0 = all; otherwise an evenly spaced subset)")
                                with gr.Row():
                                    pruns=gr.Slider(1,100,value=10,step=1,label="Timed runs per image")
                                    pwarm=gr.Slider(0,20,value=2,step=1,label="Warm-up per image")
                                with gr.Row():
                                    pone=gr.Button("Measure selected model",variant="primary")
                                    pall=gr.Button("Measure all models",variant="primary")
                                    pstop=gr.Button("Stop",variant="stop")
                                pstatus=gr.Markdown()
                                ptable=gr.Dataframe(headers=perf_dataset_headers(),interactive=False,label="Computer performance over dataset")
                                pcsv=gr.File(label="CSV (summary + per image)",file_count="multiple")
                                pone_event=pone.click(perf_dataset_selected,[amodel,pfiles,pdir,pfolder,plimit,aprompt,aprompt_text,athr,pruns,pwarm],[ptable,pstatus,pcsv])
                                pall_event=pall.click(perf_dataset_all,[pfiles,pdir,pfolder,plimit,aprompt,aprompt_text,athr,pruns,pwarm],[ptable,pstatus,pcsv])
                                pstop.click(None,None,None,cancels=[pone_event,pall_event])
                            an_load.click(load_annotation_image,afiles,an_editor,queue=False)
                            an_clear.click(clear_annotation_painting,an_editor,an_editor,queue=False)
                            an_save.click(save_hand_annotation,[amodel,an_editor,an_name,an_feather],[an_preview,an_status,an_legend,an_gt])
                            def show_saved_model_matrix(m):
                                prompt_updates=set_prompt_controls(m)
                                matrix,status=load_saved_perturbation_matrix(m)
                                brush_update,legend_html,gt_update=update_annotation_palette(m)
                                return prompt_updates[0],prompt_updates[1],matrix,status,brush_update,legend_html,gt_update
                            amodel.change(show_saved_model_matrix,amodel,[aprompt,aprompt_text,amatrix,astatus,an_editor,an_legend,an_gt],queue=False)
                            def run_matrix_custom(m,files,selected,typed,*settings):
                                chosen=typed if MODEL_INPUT.get(m)=="text" else selected
                                return perturb_matrix(m,files,chosen,*settings)
                            arun.click(run_matrix_custom,[amodel,afiles,aprompt,aprompt_text,athr,b1,b2,d1,d2,o1,o2,s1,s2,ox,oy,an_gt],[amatrix,astatus])
                            gr.Markdown("### Stability curves\n"
                                        "Runs 4 strengths of every perturbation automatically on the first uploaded image (17 model runs) and makes a separate plot for that model. "
                                        "Needs the ground truth above. Choose another model and run again for its own plot; another image of the same model is added to that model's plot. "
                                        "Score = metric(perturbed) / metric(unperturbed) × 100%, not capped. The metric is IoU on the masks for AffNet, AffKernel and Afford-X, and SIM on the continuous heatmaps for LOCATE, OOAL and UAD. It needs an unperturbed score of at least 0.10. Above each point: the model output. Each y-axis is zoomed to its own values. Download the figures as PDF below the plots.\n\n"
                                        "Blur 3, 5, 8, 12 px · Brightness 0.8, 0.6, 0.45, 0.3 · Occlusion square 25, 50, 100, 200 % of target area · Scale 1.25, 1.5, 2, 3 ×")
                            scurve=gr.Button("Run stability curves",variant="primary")
                            splots=[gr.Image(type="filepath",label=f"Stability curves · {t}",visible=False,interactive=False) for t in ("relative IoU","LOCATE · relative SIM","OOAL · relative SIM","UAD · relative SIM")]
                            snss=gr.Checkbox(value=False,label="Show relative NSS (LOCATE, OOAL, UAD)")
                            sstatus=gr.Markdown(); scsv=gr.File(label="Scores (CSV) and figures per model (PDF, PNG)",file_count="multiple")
                            with gr.Row():
                                sremove=gr.Button("Remove this model from plot",variant="secondary")
                                sclear=gr.Button("Clear whole plot",variant="secondary")
                            sstate=gr.State([])
                            scurve.click(lambda *v: stab_show(stab_run_auto(*v)),[amodel,afiles,aprompt,aprompt_text,athr,an_gt],[*splots,sstatus,scsv])
                            demo.load(lambda flag: (STAB_OPTIONS.update(nss=bool(flag)), stab_show(stab_restore()))[1],[snss],[*splots,sstatus,scsv,sstate])
                            sremove.click(lambda m,r: stab_show(stab_remove_model(m,r)),[amodel,sstate],[*splots,sstatus,scsv,sstate])
                            snss.change(lambda flag: (STAB_OPTIONS.update(nss=bool(flag)), stab_show(stab_restore()))[1],[snss],[*splots,sstatus,scsv,sstate])
                            sclear.click(lambda: stab_show(stab_clear()),None,[*splots,sstatus,scsv,sstate])
                        with gr.Tab("B · Clutter"):
                            gr.Markdown("Clutter scenes are preloaded below. Set a label or prompt per image; outputs are qualitative and have no independent masks or boxes.")
                            bm=gr.Dropdown(choices=pick_model_options(),label="Model",value="affnet")
                            b_controls=[]; b_prompts=[]
                            with gr.Accordion("Images and per-image labels/prompts",open=True):
                                for title,index in CLUTTER_PRESETS:
                                    with gr.Row():
                                        gr.Markdown(title,scale=1)
                                        image_path=_preset_path(_CLUTTER_IMAGES,index)
                                        b_image=gr.Image(value=image_path,type="filepath",label="Image" if image_path else "Add the missing 3-object scene",height=145)
                                        b_label=gr.Dropdown(label="Affordance / task",visible=False,allow_custom_value=True,filterable=True)
                                        b_text=gr.Textbox(label="Prompt",visible=False,placeholder="Describe the intended action")
                                    b_controls.append((b_image,b_label,b_text)); b_prompts.extend([b_label,b_text])
                            bm.change(lambda m:repeated_prompt_controls(m,len(b_controls)),bm,b_prompts)
                            br=gr.Button("Run clutter examples",variant="primary"); bs=gr.Markdown()
                            bg=gr.HTML(value=render_image_matrix("affnet","Clutter",["Scene","Input image","Model output"],clutter_preview_rows()))
                            def run_b(m,*values):
                                records=[]
                                for index,(title,_) in enumerate(CLUTTER_PRESETS):
                                    image,selected,typed=values[index*3:index*3+3]
                                    records.append({"title":title,"file":image,"prompt":_chosen_prompt(m,selected,typed)})
                                return launch_clutter(m,records)
                            br.click(run_b,[bm,*[component for row in b_controls for component in row]],[bg,bs])
                        with gr.Tab("C · Generalization"):
                            gr.Markdown("Each row compares the target with two alternatives. Set an affordance/task per image; outputs are qualitative.")
                            cm=gr.Dropdown(choices=pick_model_options(),label="Model",value="affnet")
                            c_controls=[]; c_prompts=[]
                            with gr.Accordion("Images and per-image labels/prompts",open=True):
                                for preset in GENERALIZATION_PRESETS:
                                    gr.Markdown(preset["target"])
                                    with gr.Row():
                                        for role,caption,image_index in (("target",preset["target"],preset["target_image"]),("same_function",preset["same_function"],preset["same_function_image"])):
                                            with gr.Column(scale=1):
                                                c_image=gr.Image(value=_preset_path(_GENERALIZATION_IMAGES,image_index),type="filepath",label=caption,height=145)
                                                c_label=gr.Dropdown(label="Affordance / task",visible=False,allow_custom_value=True,filterable=True)
                                                c_text=gr.Textbox(label="Prompt",visible=False,placeholder="Describe the intended action")
                                            c_controls.append((c_image,c_label,c_text)); c_prompts.extend([c_label,c_text])
                            cm.change(lambda m:repeated_prompt_controls(m,len(c_controls)),cm,c_prompts)
                            cr=gr.Button("Run generalization examples",variant="primary"); cs=gr.Markdown()
                            cg=gr.HTML(value=render_generalization_matrix("affnet",generalization_preview_items()))
                            def run_c(m,*values):
                                records=[]
                                for target_index,preset in enumerate(GENERALIZATION_PRESETS):
                                    record={"target":preset["target"],"target_title":preset["target"],"same_function":preset["same_function"]}
                                    for role_index,key in enumerate(("target","same_function")):
                                        offset=target_index*6+role_index*3
                                        image,selected,typed=values[offset:offset+3]
                                        record[f"{key}_image"]=image; record[f"{key}_prompt"]=_chosen_prompt(m,selected,typed)
                                    records.append(record)
                                return launch_generalization(m,records)
                            cr.click(run_c,[cm,*[component for row in c_controls for component in row]],[cg,cs])
        with gr.Tab("Results"):
            gr.Markdown("## Official results")
            official=gr.Dataframe(headers=["Model","Dataset","Official split","Reported scores"],value=official_rows(),interactive=False)
            with gr.Accordion("Compare completed splits",open=True):
                with gr.Row():
                    compare_model=gr.Dropdown(choices=pick_model_options(),label="Model",value="affnet")
                    compare_split=gr.Dropdown(choices=[("Test","Test")],label="Dataset split",value="Test")
                compare_table=gr.Dataframe(headers=["Dataset split","Images","mIoU","F-beta"],value=[["Test","14,020","0.633","0.698"]],interactive=False)
                compare_model.change(update_comparison,[compare_model,compare_split],[compare_split,compare_table])
                compare_split.change(lambda m,s:update_comparison(m,s)[1],[compare_model,compare_split],compare_table)
            with gr.Tabs():
                with gr.Tab("Qualitative examples"):
                    with gr.Row():
                        qm=gr.Dropdown(choices=pick_model_options(),label="Model",value="locate")
                        qsplit=gr.Dropdown(choices=qualitative_split_choices("locate"),label="Dataset split",value="Seen")
                        qmode=gr.Radio(["Representative","Lowest score"],value="Representative",label="Examples")
                    qgallery=gr.Gallery(label="Saved examples",columns=1,height=500)
                    qm.change(lambda m:gr.update(choices=qualitative_split_choices(m),value=(qualitative_split_choices(m)[0][1] if qualitative_split_choices(m) else None)),qm,qsplit)
                    qm.change(qualitative_gallery,[qm,qsplit,qmode],qgallery); qsplit.change(qualitative_gallery,[qm,qsplit,qmode],qgallery); qmode.change(qualitative_gallery,[qm,qsplit,qmode],qgallery)
                with gr.Tab("AffNet · Jaccard"):
                    gr.HTML(value=affnet_chart_html())
            gr.Markdown("## Computer performance")
            perf=gr.Dataframe(headers=performance_headers(),value=computer_rows(),interactive=False)
            gr.Button("Refresh results").click(lambda:(official_rows(),computer_rows()),None,[official,perf])
            with gr.Accordion("Saved image-run storage",open=False):
                storage_choices,storage_summary=saved_image_run_choices()
                storage_run=gr.Dropdown(choices=storage_choices,label="Perturbation or custom-image run",value=None)
                storage_status=gr.Markdown(storage_summary)
                storage_confirm=gr.Checkbox(label="Delete only the selected run permanently",value=False)
                with gr.Row():
                    storage_refresh=gr.Button("Refresh run list",variant="secondary")
                    storage_delete=gr.Button("Delete selected run",variant="stop")
                storage_refresh.click(refresh_saved_image_run_choices,None,[storage_run,storage_status])
                storage_delete.click(delete_saved_image_run,[storage_run,storage_confirm],[storage_run,storage_confirm,storage_status])
if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1",server_port=None,inbrowser=True,theme=gr.themes.Base(primary_hue="zinc",secondary_hue="zinc",neutral_hue="zinc"),css=STYLE)
