#!/usr/bin/env python3
from __future__ import annotations

import argparse
import cgi
import importlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote
from urllib.request import urlretrieve

import cv2
import numpy as np

from models.model_interface import (
    MODEL_SPECS,
    get_model_spec,
    model_for_quality,
    model_specs_payload,
    quality_values,
)


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
BAT_DIR = APP_DIR / "bat"
TOOLS_DIR = APP_DIR / "tools"
MODELS_DIR = APP_DIR / "models"
TMP_DIR = APP_DIR / ".watermark_ui_tmp"
OUTPUT_CONFIG = APP_DIR / ".watermark_ui_output.json"
DEFAULT_OUTPUT_DIR = Path.home() / "Desktop" / "cleanwater"
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
OUTPUT_DIR_CHOSEN = False
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
QUALITY_MODES = quality_values()
LAMA_MODEL_MANAGER = None
LAMA_MODEL_LOCK = threading.Lock()
LAMA_MODEL_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
LAMA_MODEL_PATH = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "big-lama.pt"
LAMA_MODEL_MIN_BYTES = 100 * 1024 * 1024
REFINE_INSTALL_SCRIPT = BAT_DIR / "install_lama_refine.bat"
LAMA_DOWNLOAD_SCRIPT = BAT_DIR / "download_lama_model.bat"
PROPAINTER_INSTALL_SCRIPT = BAT_DIR / "install_propainter.bat"
PROPAINTER_REPO_DIR = MODELS_DIR / "propainter" / "ProPainter"
PROPAINTER_INFERENCE_SCRIPT = PROPAINTER_REPO_DIR / "inference_propainter.py"
PROPAINTER_WEIGHTS_DIR = PROPAINTER_REPO_DIR / "weights"
PROPAINTER_WEIGHT_FILES = {
    "ProPainter.pth": 10 * 1024 * 1024,
    "recurrent_flow_completion.pth": 10 * 1024 * 1024,
    "raft-things.pth": 10 * 1024 * 1024,
}
REFINE_MODES = {"refine", "refine_pro"}
PROPAINTER_MODES = {"propainter_video"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".flv", ".m4v"}


def bundled_path(name: str) -> Path | None:
    bundle_dir = getattr(sys, "_MEIPASS", "")
    if not bundle_dir:
        return None
    path = Path(bundle_dir) / name
    return path if path.exists() else None


def find_ffmpeg() -> str:
    imageio_ffmpeg_path = None
    try:
        import imageio_ffmpeg

        imageio_ffmpeg_path = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        imageio_ffmpeg_path = None

    ffmpeg_candidates = [
        bundled_path("ffmpeg.exe"),
        TOOLS_DIR / "ffmpeg.exe",
        APP_DIR / "ffmpeg.exe",
        imageio_ffmpeg_path,
        Path(shutil.which("ffmpeg")) if shutil.which("ffmpeg") else None,
    ]
    return next((str(path) for path in ffmpeg_candidates if path and path.exists()), "")


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>本地水印去除工具</title>
  <style>
    :root {
      --bg: #f4f6f8;
      --panel: #ffffff;
      --line: #d8dee6;
      --text: #18212f;
      --muted: #657184;
      --accent: #0f766e;
      --accent-dark: #0b5d57;
      --danger: #c2410c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Microsoft YaHei", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      overflow: hidden;
    }
    .app {
      display: grid;
      grid-template-columns: minmax(0, 1fr) clamp(380px, 32vw, 460px);
      height: 100vh;
    }
    .workspace {
      min-width: 0;
      display: flex;
      flex-direction: column;
      border-right: 1px solid var(--line);
      background: #e8edf2;
    }
    .topbar {
      min-height: 58px;
      padding: 0 18px;
      display: flex;
      align-items: center;
      justify-content: flex-start;
      gap: 0;
      background: var(--panel);
      border-bottom: 1px solid var(--line);
      flex-shrink: 0;
      min-width: 0;
    }
    .title {
      font-size: 18px;
      font-weight: 700;
    }
    .file-name {
      margin-left: auto;
      color: var(--muted);
      font-size: 13px;
      max-width: 34vw;
      overflow: hidden;
      white-space: nowrap;
      text-overflow: ellipsis;
    }
    .stage-wrap {
      flex: 1;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 18px 18px 10px;
      position: relative;
    }
    .drop {
      position: absolute;
      inset: 18px;
      border: 2px dashed #9aa7b8;
      background: #ffffffcc;
      display: flex;
      align-items: center;
      justify-content: center;
      text-align: center;
      color: var(--muted);
      font-size: 17px;
      z-index: 5;
    }
    .drop.drag {
      border-color: var(--accent);
      color: var(--accent-dark);
      background: #f0fdfaee;
    }
    .canvas-shell {
      width: 100%;
      height: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      min-width: 0;
      min-height: 0;
    }
    .canvas-box {
      position: relative;
      max-width: 100%;
      max-height: 100%;
      background: #0f172a;
      box-shadow: 0 10px 26px #0f172a33;
      overflow: hidden;
    }
    canvas {
      display: block;
      max-width: 100%;
      max-height: calc(100vh - 176px);
    }
    #maskCanvas, #editCanvas {
      position: absolute;
      inset: 0;
      cursor: crosshair;
      touch-action: none;
    }
    #maskCanvas { pointer-events: none; }
    #editCanvas { z-index: 3; }
    video { display: none; }
    .sidebar {
      background: var(--panel);
      display: flex;
      flex-direction: column;
      min-height: 0;
      overflow-y: auto;
      overflow-x: hidden;
    }
    .section {
      padding: 16px;
      border-bottom: 1px solid var(--line);
    }
    .section.resizable-panel {
      flex: 0 0 auto;
      overflow: visible;
      min-height: 0;
      max-height: none;
    }
    .sidebar-resizer {
      display: none;
    }
    .sidebar-resizer:hover,
    .sidebar-resizer.dragging {
      background: #e2e8f0;
    }
    .section h2 {
      margin: 0 0 12px;
      font-size: 14px;
      color: #243244;
    }
    .row {
      display: grid;
      grid-template-columns: 88px minmax(0, 1fr);
      gap: 10px;
      align-items: center;
      margin-bottom: 12px;
      font-size: 13px;
    }
    .row:last-child { margin-bottom: 0; }
    input[type="range"] { width: 100%; }
    input[type="number"], select {
      width: 100%;
      height: 34px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 0 8px;
      background: #fff;
      color: var(--text);
    }
    select option:disabled {
      color: #94a3b8;
    }
    .buttons {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    button, .file-button {
      height: 36px;
      border: 1px solid #cbd5e1;
      background: #fff;
      color: var(--text);
      border-radius: 6px;
      cursor: pointer;
      font-size: 13px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      text-decoration: none;
    }
    button:hover, .file-button:hover { background: #f8fafc; }
    button.active {
      border-color: var(--accent);
      background: #ccfbf1;
      color: #134e4a;
      font-weight: 700;
    }
    button.primary {
      width: 100%;
      height: 42px;
      border-color: var(--accent);
      background: var(--accent);
      color: #fff;
      font-weight: 700;
    }
    button.primary:hover { background: var(--accent-dark); }
    button.primary:disabled {
      background: #9aa7b8;
      border-color: #9aa7b8;
      cursor: not-allowed;
    }
    button.danger {
      color: var(--danger);
    }
    .status {
      flex: 0 0 auto;
      min-height: 0;
      padding: 16px;
      overflow: visible;
      font-size: 13px;
      color: var(--muted);
      line-height: 1.5;
    }
    .timeline-panel {
      flex: 0 0 auto;
      display: grid;
      grid-template-columns: minmax(0, 1fr) 112px;
      gap: 12px;
      align-items: center;
      margin: 0 18px 16px;
      padding: 12px 14px;
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: 12px;
      box-shadow: 0 8px 20px #0f172a14;
    }
    .timeline-main {
      display: grid;
      grid-template-columns: 58px minmax(0, 1fr);
      gap: 12px;
      align-items: center;
      min-width: 0;
    }
    .timeline-label {
      font-size: 13px;
      color: var(--muted);
      white-space: nowrap;
    }
    .timeline-panel input[type="number"] {
      height: 36px;
      text-align: center;
      font-variant-numeric: tabular-nums;
    }
    .progress {
      height: 8px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin: 10px 0 12px;
    }
    .topbar .progress {
      flex: 0 1 240px;
      width: 240px;
      margin: 0 0 0 36px;
    }
    .progress-readout {
      flex: 0 0 76px;
      margin-left: 10px;
      color: var(--muted);
      font-size: 13px;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    .bar {
      height: 100%;
      width: 0;
      background: var(--accent);
      transition: width .25s ease;
    }
    #startBtn.topbar-start {
      flex: 0 0 86px;
      width: 86px;
      height: 34px;
      margin-left: 8px;
    }
    .output {
      word-break: break-all;
      color: var(--text);
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 8px;
      margin-top: 8px;
    }
    .inline-fields {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .mini-list {
      margin-top: 8px;
      padding: 8px;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      background: #f8fafc;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
      max-height: 110px;
      overflow: auto;
    }
    .mini-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 4px 0;
      border-bottom: 1px solid #e2e8f0;
    }
    .mini-item:last-child { border-bottom: none; }
    .tiny-button {
      height: 24px;
      padding: 0 8px;
      font-size: 12px;
      flex: 0 0 auto;
    }
    .file-actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .file-actions .wide { grid-column: 1 / -1; }
    .output-name-input {
      flex: 0 0 168px;
      width: 168px;
      height: 34px;
      margin-left: 18px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 0 10px;
      background: #fff;
      color: var(--text);
      font-size: 13px;
    }
    .queue-panel {
      position: absolute;
      left: 18px;
      top: 54px;
      width: 178px;
      z-index: 8;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #f8fafcf2;
      box-shadow: 0 12px 28px #0f172a24;
      overflow: hidden;
      backdrop-filter: blur(6px);
    }
    .queue-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 10px;
      border-bottom: 1px solid #e2e8f0;
      color: #243244;
      font-size: 12px;
      font-weight: 700;
      cursor: move;
      user-select: none;
    }
    .queue-percent {
      min-width: 34px;
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    .queue-done-count {
      color: #dc2626;
      font-weight: 800;
    }
    .queue-total-count {
      color: #94a3b8;
      font-weight: 700;
    }
    .queue-list {
      max-height: 360px;
      overflow-y: auto;
    }
    .queue-item {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 42px;
      gap: 8px;
      align-items: center;
      height: 24px;
      padding: 0 10px;
      color: var(--muted);
      font-size: 12px;
      border-bottom: 1px solid #e2e8f0;
    }
    .queue-item:last-child { border-bottom: none; }
    .queue-item.active {
      color: var(--text);
      background: #ecfeff;
      font-weight: 700;
    }
    .queue-item.done { color: var(--accent-dark); }
    .queue-item.error { color: var(--danger); }
    .queue-name {
      overflow: hidden;
      white-space: nowrap;
      text-overflow: ellipsis;
    }
    .queue-value {
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    .mode-note {
      margin: -4px 0 12px 98px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }
    .download-link {
      margin-top: 10px;
      width: 100%;
      border-color: var(--accent);
      color: var(--accent-dark);
    }
    .hidden { display: none; }
    @media (max-width: 920px) {
      body { overflow: auto; height: auto; }
      .app { grid-template-columns: 1fr; height: auto; min-height: 100vh; }
      .topbar { height: auto; padding: 10px 14px; flex-wrap: wrap; gap: 12px; }
      .topbar .progress { order: 3; flex: 1 1 calc(100% - 88px); width: auto; margin-left: 0; }
      .progress-readout { order: 3; flex-basis: 76px; margin-left: 0; }
      .output-name-input { flex: 1 1 calc(100% - 108px); width: auto; margin-left: 0; }
      #startBtn.topbar-start { flex-basis: 86px; width: 86px; margin-left: 0; }
      .file-name { max-width: none; flex: 1 1 100%; margin-left: 0; }
      .workspace { min-height: 68vh; border-right: none; border-bottom: 1px solid var(--line); }
      .sidebar { min-height: 420px; }
      .queue-panel { left: 14px; top: 48px; width: 172px; }
      .timeline-panel { grid-template-columns: 1fr; margin: 0 14px 14px; }
      .timeline-main { grid-template-columns: 48px minmax(0, 1fr); }
      canvas { max-height: 58vh; }
    }
  </style>
</head>
<body>
  <div class="app">
    <main class="workspace">
      <div class="topbar">
        <div class="title">本地水印去除工具</div>
        <div class="progress"><div class="bar" id="progressBar"></div></div>
        <div class="progress-readout" id="progressText">0/0</div>
        <input id="outputNameInput" class="output-name-input" type="text" maxlength="80" placeholder="输出名称">
        <button id="startBtn" class="primary topbar-start" type="button" disabled>启动</button>
        <div class="file-name" id="fileName">未选择视频</div>
      </div>
      <div class="stage-wrap" id="dropZone">
        <div class="drop" id="dropText">拖入视频，或点击右侧选择文件</div>
        <div class="canvas-shell">
          <div class="canvas-box" id="canvasBox">
            <canvas id="baseCanvas"></canvas>
            <canvas id="maskCanvas"></canvas>
            <canvas id="editCanvas"></canvas>
          </div>
        </div>
        <video id="video" muted playsinline></video>
        <div class="queue-panel" id="queuePanel">
          <div class="queue-head" id="queueHead">
            <span>处理视频队列</span>
            <span id="queuePercent" class="queue-percent">0</span>
          </div>
          <div id="queueList" class="queue-list">
            <div class="queue-item"><span class="queue-name">暂无队列</span><span class="queue-value">0</span></div>
          </div>
        </div>
      </div>
      <div class="timeline-panel" id="previewSection">
        <div class="timeline-main">
          <label class="timeline-label" for="timeRange">预览帧</label>
          <input id="timeRange" type="range" min="0" max="1" value="0" step="0.01" disabled>
        </div>
        <input id="timeNumber" type="number" min="0" value="0" step="0.1" disabled>
      </div>
    </main>

    <aside class="sidebar">
      <div class="section">
        <h2>文件</h2>
        <div class="file-actions">
          <label class="file-button" for="fileInput">选择视频</label>
          <label class="file-button" for="imageInput">选择图片</label>
          <label class="file-button wide" for="batchInput">批量导入视频</label>
        </div>
        <input class="hidden" id="fileInput" type="file" accept="video/*">
        <input class="hidden" id="imageInput" type="file" accept="image/*">
        <input class="hidden" id="batchInput" type="file" accept="video/*" multiple>
      </div>

      <div class="section resizable-panel" id="toolsSection">
        <h2>涂抹工具</h2>
        <div class="buttons" style="margin-bottom:12px">
          <button id="paintBtn" class="active" type="button">涂抹</button>
          <button id="eraseBtn" type="button">擦除</button>
        </div>
        <div class="row">
          <label>框选</label>
          <select id="shapeSelect">
            <option value="rect">长方形</option>
            <option value="square">正方形</option>
            <option value="circle">圆形</option>
          </select>
        </div>
        <div class="row">
          <label>笔刷</label>
          <input id="brushSize" type="range" min="4" max="120" value="36">
        </div>
        <div class="row">
          <label>大小</label>
          <input id="brushNumber" type="number" min="4" max="120" value="36">
        </div>
        <div class="buttons">
          <button id="clearBtn" class="danger" type="button">清空涂抹</button>
          <button id="regionBtn" type="button">框选区域</button>
        </div>
        <div class="buttons" style="margin-top:8px">
          <button id="saveMaskBtn" type="button" style="grid-column:1 / -1">保存模板</button>
        </div>
        <button id="loadTemplateBtn" type="button" style="width:100%;margin-top:8px">加载模板</button>
        <input class="hidden" id="templateInput" type="file" accept="image/png,image/*">
      </div>

      <div class="section">
        <h2>处理</h2>
        <div class="row">
          <label>模型</label>
          <select id="modelSelect">
            <option value="opencv_smart" selected>智能填充</option>
          </select>
        </div>
        <div class="row">
          <label>模式</label>
          <select id="qualityMode">
            <option value="smart" selected>智能填充</option>
          </select>
        </div>
        <div class="mode-note" id="refineStatus">智能填充会根据周围像素颜色和纹理进行修复。</div>
        <div class="row">
          <label>半径</label>
          <input id="radius" type="number" min="1" max="12" value="4">
        </div>
        <div class="row">
          <label>质量</label>
          <input id="crf" type="number" min="12" max="32" value="20">
        </div>
        <div class="row">
          <label>时间段</label>
          <div class="inline-fields">
            <input id="segmentStart" type="number" min="0" value="0" step="0.1" title="开始秒">
            <input id="segmentEnd" type="number" min="0" value="3" step="0.1" title="结束秒">
          </div>
        </div>
        <div class="buttons">
          <button id="setSegmentBtn" type="button">取当前3秒</button>
          <button id="addSegmentBtn" type="button">添加时间段</button>
        </div>
        <button id="clearAdvancedBtn" class="danger" type="button" style="width:100%;margin-top:8px">清空时间段</button>
        <div id="segmentList" class="mini-list">未添加时间段：当前 mask 会应用到整段视频。</div>
      </div>

      <div class="status">
        <div id="statusText">等待视频。</div>
        <div id="outputPath" class="output hidden"></div>
        <button id="openOutputDirBtn" class="file-button download-link" type="button">打开输出文件夹</button>
      </div>
    </aside>
  </div>

  <script>
    const fileInput = document.getElementById('fileInput');
    const imageInput = document.getElementById('imageInput');
    const batchInput = document.getElementById('batchInput');
    const dropZone = document.getElementById('dropZone');
    const dropText = document.getElementById('dropText');
    const fileName = document.getElementById('fileName');
    const video = document.getElementById('video');
    const baseCanvas = document.getElementById('baseCanvas');
    const maskCanvas = document.getElementById('maskCanvas');
    const editCanvas = document.getElementById('editCanvas');
    const canvasBox = document.getElementById('canvasBox');
    const baseCtx = baseCanvas.getContext('2d');
    const maskCtx = maskCanvas.getContext('2d');
    const editCtx = editCanvas.getContext('2d');
    const timeRange = document.getElementById('timeRange');
    const timeNumber = document.getElementById('timeNumber');
    const brushSize = document.getElementById('brushSize');
    const brushNumber = document.getElementById('brushNumber');
    const paintBtn = document.getElementById('paintBtn');
    const eraseBtn = document.getElementById('eraseBtn');
    const clearBtn = document.getElementById('clearBtn');
    const regionBtn = document.getElementById('regionBtn');
    const shapeSelect = document.getElementById('shapeSelect');
    const saveMaskBtn = document.getElementById('saveMaskBtn');
    const loadTemplateBtn = document.getElementById('loadTemplateBtn');
    const templateInput = document.getElementById('templateInput');
    const startBtn = document.getElementById('startBtn');
    const statusText = document.getElementById('statusText');
    const progressBar = document.getElementById('progressBar');
    const progressText = document.getElementById('progressText');
    const outputNameInput = document.getElementById('outputNameInput');
    const outputPath = document.getElementById('outputPath');
    const openOutputDirBtn = document.getElementById('openOutputDirBtn');
    const radius = document.getElementById('radius');
    const crf = document.getElementById('crf');
    const modelSelect = document.getElementById('modelSelect');
    const qualityMode = document.getElementById('qualityMode');
    const refineStatus = document.getElementById('refineStatus');
    const segmentStart = document.getElementById('segmentStart');
    const segmentEnd = document.getElementById('segmentEnd');
    const setSegmentBtn = document.getElementById('setSegmentBtn');
    const addSegmentBtn = document.getElementById('addSegmentBtn');
    const clearAdvancedBtn = document.getElementById('clearAdvancedBtn');
    const segmentList = document.getElementById('segmentList');
    const queuePanel = document.getElementById('queuePanel');
    const queueHead = document.getElementById('queueHead');
    const queuePercent = document.getElementById('queuePercent');
    const queueList = document.getElementById('queueList');

    let currentFile = null;
    let currentMediaType = '';
    let currentImage = null;
    let objectUrl = null;
    let tool = 'paint';
    let drawing = false;
    let lastPoint = null;
    let shapeStart = null;
    let shapeSnapshot = null;
    let editableShape = null;
    let editableBase = null;
    let editAction = null;
    let editStartPoint = null;
    let editStartShape = null;
    let currentJobId = '';
    let maskSegments = [];
    let batchQueue = [];
    let batchRunning = false;
    let modelCatalog = [];

    function setStatus(text) {
      statusText.textContent = text;
    }

    function setJobStatus(text) {
      setStatus((text || '').replace(/：\d+\/(?:\d+|\?)\s*帧/, '。'));
    }

    function setProgress(value) {
      progressBar.style.width = `${Math.max(0, Math.min(100, value))}%`;
    }

    function setProgressText(processed = 0, total = 0) {
      const done = Number.isFinite(Number(processed)) ? Number(processed) : 0;
      const count = Number.isFinite(Number(total)) ? Number(total) : 0;
      progressText.textContent = `${done}/${count || 0}`;
    }

    function mediaKind(file) {
      if (!file) return '';
      if (file.type.startsWith('image/')) return 'image';
      if (file.type.startsWith('video/')) return 'video';
      const lower = file.name.toLowerCase();
      if (/\.(png|jpe?g|webp|bmp|tiff?)$/.test(lower)) return 'image';
      if (/\.(mp4|mov|mkv|avi|webm|wmv|flv|m4v)$/.test(lower)) return 'video';
      return '';
    }

    function shortName(name) {
      const stem = (name || '').replace(/\.[^.]+$/, '');
      return stem.length > 10 ? stem.slice(0, 10) : stem || '未命名';
    }

    function resetTimelineForImage() {
      timeRange.disabled = true;
      timeNumber.disabled = true;
      timeRange.max = '1';
      timeRange.value = '0';
      timeNumber.max = '1';
      timeNumber.value = '0';
      segmentStart.value = '0.00';
      segmentEnd.value = '0.00';
    }

    function renderQueue() {
      if (!queueList || !queuePercent) return;
      if (!batchQueue.length) {
        queuePercent.innerHTML = '<span class="queue-done-count">0</span><span class="queue-total-count">/0</span>';
        queueList.innerHTML = '<div class="queue-item"><span class="queue-name">暂无队列</span><span class="queue-value">0</span></div>';
        return;
      }
      const total = batchQueue.length;
      const done = batchQueue.filter(item => item.status === 'done').length;
      queuePercent.innerHTML = `<span class="queue-done-count">${done}</span><span class="queue-total-count">/${total}</span>`;
      queueList.innerHTML = '';
      batchQueue.forEach(item => {
        const row = document.createElement('div');
        row.className = `queue-item ${item.status || ''}`;
        const name = document.createElement('span');
        name.className = 'queue-name';
        name.title = item.file.name;
        name.textContent = shortName(item.file.name);
        const value = document.createElement('span');
        value.className = 'queue-value';
        value.textContent = String(Math.round(Number(item.progress) || 0));
        row.appendChild(name);
        row.appendChild(value);
        queueList.appendChild(row);
      });
    }

    function updateQueueItem(index, updates) {
      if (!batchQueue[index]) return;
      batchQueue[index] = { ...batchQueue[index], ...updates };
      renderQueue();
    }

    function clampQueuePosition(left, top) {
      const parent = dropZone.getBoundingClientRect();
      const box = queuePanel.getBoundingClientRect();
      const maxLeft = Math.max(0, parent.width - box.width - 8);
      const maxTop = Math.max(0, parent.height - box.height - 8);
      return {
        left: Math.max(8, Math.min(maxLeft, left)),
        top: Math.max(8, Math.min(maxTop, top))
      };
    }

    function setQueuePosition(left, top, persist = true) {
      const pos = clampQueuePosition(left, top);
      queuePanel.style.left = `${Math.round(pos.left)}px`;
      queuePanel.style.top = `${Math.round(pos.top)}px`;
      if (persist) {
        localStorage.setItem('watermark-ui-queue-pos', JSON.stringify(pos));
      }
    }

    function restoreQueuePosition() {
      try {
        const saved = JSON.parse(localStorage.getItem('watermark-ui-queue-pos') || 'null');
        if (saved && Number.isFinite(saved.left) && Number.isFinite(saved.top)) {
          setQueuePosition(saved.left, saved.top, false);
          return;
        }
      } catch (error) {}
      setQueuePosition(18, 54, false);
    }

    function initQueueDrag() {
      if (!queuePanel || !queueHead) return;
      queueHead.addEventListener('pointerdown', event => {
        event.preventDefault();
        const parentRect = dropZone.getBoundingClientRect();
        const panelRect = queuePanel.getBoundingClientRect();
        const startX = event.clientX;
        const startY = event.clientY;
        const startLeft = panelRect.left - parentRect.left;
        const startTop = panelRect.top - parentRect.top;
        queueHead.setPointerCapture(event.pointerId);

        const onMove = moveEvent => {
          setQueuePosition(startLeft + moveEvent.clientX - startX, startTop + moveEvent.clientY - startY, false);
        };
        const onDone = () => {
          const left = parseFloat(queuePanel.style.left) || 18;
          const top = parseFloat(queuePanel.style.top) || 54;
          setQueuePosition(left, top, true);
          queueHead.removeEventListener('pointermove', onMove);
          queueHead.removeEventListener('pointerup', onDone);
          queueHead.removeEventListener('pointercancel', onDone);
        };

        queueHead.addEventListener('pointermove', onMove);
        queueHead.addEventListener('pointerup', onDone);
        queueHead.addEventListener('pointercancel', onDone);
      });
    }

    function modelFitsCurrentMedia(model) {
      if (!currentMediaType) return true;
      return model.media === 'image_video' || model.media === currentMediaType;
    }

    function availableModels() {
      return modelCatalog.filter(model => model.available && modelFitsCurrentMedia(model));
    }

    function currentModel() {
      return modelCatalog.find(model => model.id === modelSelect.value) || availableModels()[0] || modelCatalog[0] || null;
    }

    function modeText(model, mode) {
      if (!mode) return '';
      return model && model.modes && model.modes.length > 1 ? `${mode.label}` : mode.label;
    }

    function renderModelStatus(model) {
      if (!model) {
        refineStatus.textContent = '正在检查模型环境...';
        return;
      }
      if (!model.available) {
        refineStatus.textContent = `${model.label} 不可用：${model.reason || model.install_hint || '未安装'}。`;
        return;
      }
      const mode = (model.modes || []).find(item => item.value === qualityMode.value);
      const device = model.device ? ` / ${model.device}` : '';
      const detail = mode?.description || model.description || '';
      refineStatus.textContent = `${model.label} 已就绪${device}：${detail}`;
    }

    function renderQualityModes(model) {
      qualityMode.innerHTML = '';
      const modes = model?.modes || [];
      modes.forEach(mode => {
        const option = document.createElement('option');
        option.value = mode.value;
        option.textContent = modeText(model, mode);
        option.title = mode.description || '';
        qualityMode.appendChild(option);
      });
      qualityMode.disabled = !model?.available || modes.length === 0;
      if (modes.length) {
        const preferred = modes.find(mode => mode.value === model.default_quality) || modes[0];
        qualityMode.value = preferred.value;
      }
      renderModelStatus(model);
    }

    function renderModelCatalog(models) {
      modelCatalog = models && models.length ? models : [{
        id: 'opencv_smart',
        label: '智能填充',
        available: true,
        reason: '',
        device: 'CPU',
        default_quality: 'smart',
        description: '内置 OpenCV 修复，无需额外模型。',
        modes: [{ value: 'smart', label: '智能填充', description: '根据周围像素颜色和纹理进行修复。' }]
      }];

      const previous = modelSelect.value;
      modelSelect.innerHTML = '';
      modelCatalog.forEach(model => {
        const mediaOk = modelFitsCurrentMedia(model);
        const option = document.createElement('option');
        option.value = model.id;
        option.textContent = model.available && mediaOk
          ? model.label
          : `${model.label}（${model.available ? '不适用于当前文件' : '不可用'}）`;
        option.disabled = !model.available || !mediaOk;
        option.title = mediaOk
          ? (model.reason || model.install_hint || model.description || '')
          : `该模型适用于 ${model.media === 'video' ? '视频' : '图片'}。`;
        modelSelect.appendChild(option);
      });

      const selected = modelCatalog.find(model => model.id === previous && model.available)
        || availableModels()[0]
        || modelCatalog[0];
      if (selected) {
        modelSelect.value = selected.id;
        renderQualityModes(selected);
      } else {
        renderModelStatus(null);
      }
    }

    async function refreshModelStatus() {
      refineStatus.textContent = '正在检查模型环境...';
      try {
        const response = await fetch('/models-status');
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || '模型状态读取失败');
        renderModelCatalog(data.models || []);
      } catch (error) {
        renderModelCatalog([]);
        refineStatus.textContent = `模型状态读取失败：${error.message || error}`;
      }
    }

    function resizeCanvases(width, height) {
      const dimensionChanged = baseCanvas.width !== width || baseCanvas.height !== height;
      if (dimensionChanged) {
        baseCanvas.width = width;
        baseCanvas.height = height;
        maskCanvas.width = width;
        maskCanvas.height = height;
        editCanvas.width = width;
        editCanvas.height = height;
      }
      const maxW = dropZone.clientWidth - 36;
      const maxH = dropZone.clientHeight - 36;
      const scale = Math.min(maxW / width, maxH / height, 1);
      canvasBox.style.width = `${Math.round(width * scale)}px`;
      canvasBox.style.height = `${Math.round(height * scale)}px`;
      baseCanvas.style.width = '100%';
      baseCanvas.style.height = '100%';
      maskCanvas.style.width = '100%';
      maskCanvas.style.height = '100%';
      editCanvas.style.width = '100%';
      editCanvas.style.height = '100%';
      if (dimensionChanged) drawFrame();
      drawEditOverlay();
    }

    function drawFrame() {
      if (!currentFile) return;
      if (currentMediaType === 'image' && currentImage) {
        baseCtx.drawImage(currentImage, 0, 0, baseCanvas.width, baseCanvas.height);
        return;
      }
      if (currentMediaType === 'video' && video.videoWidth) {
        baseCtx.drawImage(video, 0, 0, baseCanvas.width, baseCanvas.height);
      }
    }

    function loadFile(file, keepQueue = false) {
      const kind = mediaKind(file);
      if (!file || !kind) {
        setStatus('请选择视频或图片文件。');
        return;
      }
      if (!keepQueue) {
        batchQueue = [];
        batchRunning = false;
        renderQueue();
      }
      currentFile = file;
      currentMediaType = kind;
      if (modelCatalog.length) renderModelCatalog(modelCatalog);
      currentImage = null;
      fileName.textContent = file.name;
      outputPath.classList.add('hidden');
      currentJobId = '';
      setProgress(0);
      setProgressText(0, 0);
      setStatus(kind === 'image' ? '正在读取图片。' : '正在读取视频。');
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = URL.createObjectURL(file);
      if (kind === 'image') {
        video.removeAttribute('src');
        video.load();
        const image = new Image();
        image.onload = () => {
          currentImage = image;
          resizeCanvases(image.naturalWidth, image.naturalHeight);
          maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
          clearEditState();
          resetAdvancedState();
          resetTimelineForImage();
          dropText.style.display = 'none';
          startBtn.disabled = false;
          drawFrame();
          setStatus(`已加载图片：${image.naturalWidth} x ${image.naturalHeight}`);
          setProgressText(0, 0);
        };
        image.onerror = () => {
          setStatus('图片读取失败。');
          startBtn.disabled = true;
        };
        image.src = objectUrl;
        return;
      }
      video.src = objectUrl;
      video.load();
    }

    video.addEventListener('loadedmetadata', () => {
      resizeCanvases(video.videoWidth, video.videoHeight);
      maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
      clearEditState();
      resetAdvancedState();
      const previewTime = Math.min(Math.max(0.5, video.duration * 0.08), Math.max(0, video.duration - 0.1));
      timeRange.disabled = false;
      timeNumber.disabled = false;
      timeRange.max = String(video.duration || 1);
      timeRange.value = String(previewTime);
      timeNumber.max = String(video.duration || 1);
      timeNumber.value = previewTime.toFixed(2);
      segmentStart.value = '0.00';
      segmentEnd.value = Math.min(3, video.duration || 3).toFixed(2);
      video.currentTime = previewTime;
      dropText.style.display = 'none';
      startBtn.disabled = false;
      setStatus(`已加载：${video.videoWidth} x ${video.videoHeight}`);
      setProgressText(0, 0);
    });

    video.addEventListener('seeked', drawFrame);

    function seekTo(value) {
      if (!currentFile || currentMediaType !== 'video') return;
      const t = Math.max(0, Math.min(video.duration || 0, Number(value) || 0));
      timeRange.value = String(t);
      timeNumber.value = t.toFixed(2);
      video.currentTime = t;
    }

    timeRange.addEventListener('input', () => seekTo(timeRange.value));
    timeNumber.addEventListener('change', () => seekTo(timeNumber.value));
    modelSelect.addEventListener('change', () => renderQualityModes(currentModel()));
    qualityMode.addEventListener('change', () => renderModelStatus(currentModel()));

    fileInput.addEventListener('change', () => loadFile(fileInput.files[0]));
    imageInput.addEventListener('change', () => loadFile(imageInput.files[0]));
    batchInput.addEventListener('change', () => {
      const files = Array.from(batchInput.files || []).filter(file => mediaKind(file) === 'video');
      if (!files.length) {
        setStatus('请选择视频文件进行批量处理。');
        return;
      }
      batchQueue = files.map(file => ({ file, progress: 0, status: 'pending' }));
      renderQueue();
      loadFile(files[0], true);
      setStatus(`已导入 ${files.length} 个视频。画好 mask 后点击“启动”自动处理。`);
    });

    ['dragenter', 'dragover'].forEach(eventName => {
      dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropText.classList.add('drag');
      });
    });
    ['dragleave', 'drop'].forEach(eventName => {
      dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropText.classList.remove('drag');
      });
    });
    dropZone.addEventListener('drop', event => {
      const files = Array.from(event.dataTransfer.files || []);
      const videos = files.filter(file => mediaKind(file) === 'video');
      if (videos.length > 1) {
        batchQueue = videos.map(file => ({ file, progress: 0, status: 'pending' }));
        renderQueue();
        loadFile(videos[0], true);
        setStatus(`已导入 ${videos.length} 个视频。画好 mask 后点击“启动”自动处理。`);
        return;
      }
      loadFile(files[0]);
    });

    function canvasPoint(event) {
      const rect = editCanvas.getBoundingClientRect();
      return {
        x: (event.clientX - rect.left) * editCanvas.width / rect.width,
        y: (event.clientY - rect.top) * editCanvas.height / rect.height
      };
    }

    function clampShape(shape) {
      const out = { ...shape };
      out.w = Math.max(2, out.w);
      out.h = Math.max(2, out.h);
      if (out.type === 'square' || out.type === 'circle') {
        const side = Math.max(out.w, out.h);
        out.w = side;
        out.h = side;
      }
      out.x = Math.max(0, Math.min(maskCanvas.width - out.w, out.x));
      out.y = Math.max(0, Math.min(maskCanvas.height - out.h, out.y));
      return out;
    }

    function stroke(from, to) {
      const size = Number(brushSize.value) || 36;
      maskCtx.save();
      maskCtx.lineCap = 'round';
      maskCtx.lineJoin = 'round';
      maskCtx.lineWidth = size;
      if (tool === 'erase') {
        maskCtx.globalCompositeOperation = 'destination-out';
        maskCtx.strokeStyle = 'rgba(0,0,0,1)';
      } else {
        maskCtx.globalCompositeOperation = 'source-over';
        maskCtx.strokeStyle = 'rgba(255,45,45,0.62)';
      }
      maskCtx.beginPath();
      maskCtx.moveTo(from.x, from.y);
      maskCtx.lineTo(to.x, to.y);
      maskCtx.stroke();
      maskCtx.restore();
    }

    function shapeBounds(from, to) {
      let x1 = from.x;
      let y1 = from.y;
      let x2 = to.x;
      let y2 = to.y;
      const mode = shapeSelect.value;
      if (mode === 'square' || mode === 'circle') {
        const side = Math.max(Math.abs(x2 - x1), Math.abs(y2 - y1));
        x2 = x2 < x1 ? x1 - side : x1 + side;
        y2 = y2 < y1 ? y1 - side : y1 + side;
      }
      const x = Math.min(x1, x2);
      const y = Math.min(y1, y2);
      const w = Math.abs(x2 - x1);
      const h = Math.abs(y2 - y1);
      return { x, y, w, h };
    }

    function shapeFromPoints(from, to) {
      const box = shapeBounds(from, to);
      return clampShape({ ...box, type: shapeSelect.value });
    }

    function drawShapeObject(shape) {
      const box = clampShape(shape);
      if (box.w < 2 || box.h < 2) return;
      maskCtx.save();
      maskCtx.globalCompositeOperation = 'source-over';
      maskCtx.fillStyle = 'rgba(255,45,45,0.50)';
      if (box.type === 'circle') {
        const r = Math.min(box.w, box.h) / 2;
        maskCtx.beginPath();
        maskCtx.arc(box.x + box.w / 2, box.y + box.h / 2, r, 0, Math.PI * 2);
        maskCtx.fill();
      } else {
        maskCtx.fillRect(box.x, box.y, box.w, box.h);
      }
      maskCtx.restore();
    }

    function drawEditOverlay() {
      if (!editCtx) return;
      editCtx.clearRect(0, 0, editCanvas.width, editCanvas.height);
      if (!editableShape) return;
      const box = clampShape(editableShape);
      editCtx.save();
      editCtx.strokeStyle = '#14b8a6';
      editCtx.lineWidth = Math.max(2, editCanvas.width / editCanvas.getBoundingClientRect().width * 2);
      editCtx.setLineDash([8, 5]);
      if (box.type === 'circle') {
        const r = Math.min(box.w, box.h) / 2;
        editCtx.beginPath();
        editCtx.arc(box.x + box.w / 2, box.y + box.h / 2, r, 0, Math.PI * 2);
        editCtx.stroke();
      } else {
        editCtx.strokeRect(box.x, box.y, box.w, box.h);
      }
      editCtx.setLineDash([]);
      editHandles(box).forEach(handle => {
        editCtx.fillStyle = '#ffffff';
        editCtx.strokeStyle = '#0f766e';
        editCtx.lineWidth = 2;
        editCtx.fillRect(handle.x - handle.size / 2, handle.y - handle.size / 2, handle.size, handle.size);
        editCtx.strokeRect(handle.x - handle.size / 2, handle.y - handle.size / 2, handle.size, handle.size);
      });
      editCtx.restore();
    }

    function renderEditableShape() {
      if (!editableShape || !editableBase) {
        drawEditOverlay();
        return;
      }
      maskCtx.putImageData(editableBase, 0, 0);
      editableShape = clampShape(editableShape);
      drawShapeObject(editableShape);
      drawEditOverlay();
    }

    function clearEditState() {
      editableShape = null;
      editableBase = null;
      editAction = null;
      editStartPoint = null;
      editStartShape = null;
      drawEditOverlay();
    }

    function commitEditableShape() {
      if (editableShape && editableBase) {
        renderEditableShape();
      }
      clearEditState();
    }

    function editHandleSize() {
      const rect = editCanvas.getBoundingClientRect();
      return Math.max(10, 12 * editCanvas.width / Math.max(1, rect.width));
    }

    function editHandles(shape) {
      const s = editHandleSize();
      const x = shape.x, y = shape.y, w = shape.w, h = shape.h;
      return [
        { name: 'nw', x, y, size: s },
        { name: 'n', x: x + w / 2, y, size: s },
        { name: 'ne', x: x + w, y, size: s },
        { name: 'e', x: x + w, y: y + h / 2, size: s },
        { name: 'se', x: x + w, y: y + h, size: s },
        { name: 's', x: x + w / 2, y: y + h, size: s },
        { name: 'sw', x, y: y + h, size: s },
        { name: 'w', x, y: y + h / 2, size: s }
      ];
    }

    function hitEditableShape(point) {
      if (!editableShape) return null;
      const box = clampShape(editableShape);
      for (const handle of editHandles(box)) {
        if (Math.abs(point.x - handle.x) <= handle.size / 2 && Math.abs(point.y - handle.y) <= handle.size / 2) {
          return { type: 'resize', handle: handle.name };
        }
      }
      const insideRect = point.x >= box.x && point.x <= box.x + box.w && point.y >= box.y && point.y <= box.y + box.h;
      if (box.type === 'circle') {
        const cx = box.x + box.w / 2;
        const cy = box.y + box.h / 2;
        const r = Math.min(box.w, box.h) / 2;
        const insideCircle = ((point.x - cx) ** 2 + (point.y - cy) ** 2) <= r ** 2;
        return insideCircle ? { type: 'move' } : null;
      }
      return insideRect ? { type: 'move' } : null;
    }

    function cursorForHit(hit) {
      if (!hit) return tool === 'shape' ? 'crosshair' : tool === 'erase' ? 'not-allowed' : 'crosshair';
      if (hit.type === 'move') return 'move';
      const cursors = {
        n: 'ns-resize',
        s: 'ns-resize',
        e: 'ew-resize',
        w: 'ew-resize',
        nw: 'nwse-resize',
        se: 'nwse-resize',
        ne: 'nesw-resize',
        sw: 'nesw-resize'
      };
      return cursors[hit.handle] || 'move';
    }

    function resizeShapeFromHandle(original, handle, dx, dy) {
      let left = original.x;
      let top = original.y;
      let right = original.x + original.w;
      let bottom = original.y + original.h;
      if (handle.includes('w')) left += dx;
      if (handle.includes('e')) right += dx;
      if (handle.includes('n')) top += dy;
      if (handle.includes('s')) bottom += dy;
      if (right < left) [left, right] = [right, left];
      if (bottom < top) [top, bottom] = [bottom, top];
      let next = { x: left, y: top, w: right - left, h: bottom - top, type: original.type };
      if (next.type === 'square' || next.type === 'circle') {
        const side = Math.max(next.w, next.h);
        if (handle.includes('w')) next.x = right - side;
        if (handle.includes('n')) next.y = bottom - side;
        next.w = side;
        next.h = side;
      }
      return clampShape(next);
    }

    editCanvas.addEventListener('pointerdown', event => {
      if (!currentFile) return;
      lastPoint = canvasPoint(event);
      drawing = true;
      editCanvas.setPointerCapture(event.pointerId);
      if (tool === 'shape') {
        const hit = hitEditableShape(lastPoint);
        if (hit && editableShape) {
          editAction = hit;
          editStartPoint = lastPoint;
          editStartShape = { ...editableShape };
          return;
        }
        commitEditableShape();
        shapeStart = lastPoint;
        shapeSnapshot = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
        editableBase = shapeSnapshot;
        editableShape = shapeFromPoints(shapeStart, lastPoint);
        renderEditableShape();
        return;
      }
      commitEditableShape();
      stroke(lastPoint, lastPoint);
    });
    editCanvas.addEventListener('pointermove', event => {
      const point = canvasPoint(event);
      if (!drawing) {
        editCanvas.style.cursor = cursorForHit(tool === 'shape' ? hitEditableShape(point) : null);
        return;
      }
      if (!drawing || !lastPoint) return;
      if (tool === 'shape' && editAction && editableShape && editStartPoint && editStartShape) {
        const dx = point.x - editStartPoint.x;
        const dy = point.y - editStartPoint.y;
        if (editAction.type === 'move') {
          editableShape = clampShape({ ...editStartShape, x: editStartShape.x + dx, y: editStartShape.y + dy });
        } else {
          editableShape = resizeShapeFromHandle(editStartShape, editAction.handle, dx, dy);
        }
        renderEditableShape();
        lastPoint = point;
        return;
      }
      if (tool === 'shape' && shapeStart && shapeSnapshot) {
        editableShape = shapeFromPoints(shapeStart, point);
        renderEditableShape();
        lastPoint = point;
        return;
      }
      stroke(lastPoint, point);
      lastPoint = point;
    });
    editCanvas.addEventListener('pointerup', event => {
      if (tool === 'shape' && shapeStart && shapeSnapshot && !editAction) {
        const point = canvasPoint(event);
        editableShape = shapeFromPoints(shapeStart, point);
        if (editableShape.w < 4 || editableShape.h < 4) {
          maskCtx.putImageData(shapeSnapshot, 0, 0);
          clearEditState();
        } else {
          renderEditableShape();
        }
      }
      drawing = false;
      lastPoint = null;
      shapeStart = null;
      shapeSnapshot = null;
      editAction = null;
      editStartPoint = null;
      editStartShape = null;
    });
    editCanvas.addEventListener('pointercancel', () => {
      if (tool === 'shape' && shapeSnapshot) {
        maskCtx.putImageData(shapeSnapshot, 0, 0);
      }
      drawing = false;
      lastPoint = null;
      shapeStart = null;
      shapeSnapshot = null;
      clearEditState();
    });

    function setTool(next) {
      if (tool === 'shape' && next !== 'shape') {
        commitEditableShape();
      }
      tool = next;
      paintBtn.classList.toggle('active', tool === 'paint');
      eraseBtn.classList.toggle('active', tool === 'erase');
      regionBtn.classList.toggle('active', tool === 'shape');
      editCanvas.style.cursor = cursorForHit(null);
    }
    paintBtn.addEventListener('click', () => setTool('paint'));
    eraseBtn.addEventListener('click', () => setTool('erase'));
    regionBtn.addEventListener('click', () => setTool('shape'));
    clearBtn.addEventListener('click', () => {
      maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
      clearEditState();
    });

    shapeSelect.addEventListener('change', () => {
      if (editableShape) {
        editableShape.type = shapeSelect.value;
        renderEditableShape();
      }
      setTool('shape');
    });

    brushSize.addEventListener('input', () => brushNumber.value = brushSize.value);
    brushNumber.addEventListener('change', () => {
      const v = Math.max(4, Math.min(120, Number(brushNumber.value) || 36));
      brushSize.value = String(v);
      brushNumber.value = String(v);
    });

    function initSidebarResizers() {
      document.querySelectorAll('.sidebar-resizer').forEach(handle => {
        const target = document.getElementById(handle.dataset.resizeTarget);
        if (!target) return;
        const storageKey = `watermark-ui-height-${target.id}`;
        const savedHeight = Number(localStorage.getItem(storageKey));
        if (savedHeight > 0) {
          target.style.height = `${savedHeight}px`;
        }
        handle.addEventListener('pointerdown', event => {
          event.preventDefault();
          const startY = event.clientY;
          const startHeight = target.getBoundingClientRect().height;
          const oldUserSelect = document.body.style.userSelect;
          handle.classList.add('dragging');
          document.body.style.userSelect = 'none';

          const onMove = moveEvent => {
            const maxHeight = Math.max(140, window.innerHeight * 0.58);
            const nextHeight = Math.max(96, Math.min(maxHeight, startHeight + moveEvent.clientY - startY));
            target.style.height = `${Math.round(nextHeight)}px`;
          };
          const onDone = () => {
            handle.classList.remove('dragging');
            document.body.style.userSelect = oldUserSelect;
            localStorage.setItem(storageKey, String(Math.round(target.getBoundingClientRect().height)));
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onDone);
            window.removeEventListener('pointercancel', onDone);
          };

          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onDone);
          window.addEventListener('pointercancel', onDone);
        });
      });
    }

    initSidebarResizers();

    function maskHasPixels() {
      const data = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height).data;
      for (let i = 3; i < data.length; i += 4) {
        if (data[i] > 0) return true;
      }
      return false;
    }

    function maskPixelCount() {
      const data = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height).data;
      let count = 0;
      for (let i = 3; i < data.length; i += 4) {
        if (data[i] > 0) count += 1;
      }
      return count;
    }

    function canvasToBlob(canvas) {
      return new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    }

    function currentSecond() {
      if (currentMediaType !== 'video') return 0;
      return Math.max(0, Number(video.currentTime || timeNumber.value || 0) || 0);
    }

    function formatSeconds(value) {
      return `${(Number(value) || 0).toFixed(2)}s`;
    }

    function resetAdvancedState() {
      maskSegments = [];
      renderSegmentList();
    }

    function renderSegmentList() {
      if (!segmentList) return;
      if (!maskSegments.length) {
        segmentList.textContent = '未添加时间段：当前 mask 会应用到整段视频。';
        return;
      }
      segmentList.innerHTML = '';
      maskSegments.forEach((segment, index) => {
        const item = document.createElement('div');
        item.className = 'mini-item';
        const label = document.createElement('span');
        label.textContent = `${index + 1}. ${formatSeconds(segment.start)} - ${formatSeconds(segment.end)}，mask ${segment.pixels} 像素`;
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'tiny-button danger';
        remove.textContent = '删除';
        remove.addEventListener('click', () => {
          maskSegments.splice(index, 1);
          renderSegmentList();
        });
        item.appendChild(label);
        item.appendChild(remove);
        segmentList.appendChild(item);
      });
    }

    function setSegmentAroundCurrent() {
      if (!currentFile) return;
      if (currentMediaType !== 'video') {
        setStatus('图片不需要设置时间段。');
        return;
      }
      const start = currentSecond();
      const end = Math.min(video.duration || start + 3, start + 3);
      segmentStart.value = start.toFixed(2);
      segmentEnd.value = end.toFixed(2);
      setStatus(`时间段已设为 ${formatSeconds(start)} - ${formatSeconds(end)}。`);
    }

    async function addCurrentMaskSegment() {
      if (!currentFile) return;
      if (currentMediaType !== 'video') {
        setStatus('图片不需要添加时间段，当前 mask 会直接应用到整张图片。');
        return;
      }
      commitEditableShape();
      const pixels = maskPixelCount();
      if (!pixels) {
        setStatus('请先涂抹或框选出这个时间段要处理的 mask。');
        return;
      }
      const start = Math.max(0, Number(segmentStart.value) || 0);
      const end = Math.min(video.duration || Number.MAX_SAFE_INTEGER, Number(segmentEnd.value) || 0);
      if (!(end > start)) {
        setStatus('时间段结束秒必须大于开始秒。');
        return;
      }
      const blob = await canvasToBlob(maskCanvas);
      maskSegments.push({ start, end, blob, pixels });
      maskSegments.sort((a, b) => a.start - b.start || a.end - b.end);
      renderSegmentList();
      setStatus(`已添加时间段 mask：${formatSeconds(start)} - ${formatSeconds(end)}。`);
    }

    function drawMaskImage(image, clear = true) {
      if (clear) {
        maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
        clearEditState();
      } else {
        commitEditableShape();
      }
      maskCtx.drawImage(image, 0, 0, maskCanvas.width, maskCanvas.height);
    }

    async function saveMaskTemplate() {
      if (!currentFile) return;
      commitEditableShape();
      if (!maskHasPixels()) {
        setStatus('请先涂抹或识别出需要保存的 mask。');
        return;
      }
      setStatus('正在保存 mask 模板。');
      const maskBlob = await canvasToBlob(maskCanvas);
      const form = new FormData();
      form.append('mask', maskBlob, 'mask.png');
      form.append('name', currentFile.name);
      form.append('width', String(maskCanvas.width));
      form.append('height', String(maskCanvas.height));
      try {
        const response = await fetch('/save-mask', { method: 'POST', body: form });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || '保存失败');
        setStatus(`模板已保存：${data.path}`);
      } catch (error) {
        setStatus(error.message || String(error));
      }
    }

    function loadMaskTemplate(file) {
      if (!currentFile) {
        setStatus('请先加载视频，再加载模板。');
        return;
      }
      if (!file) return;
      clearEditState();
      const image = new Image();
      const url = URL.createObjectURL(file);
      image.onload = () => {
        drawMaskImage(image, true);
        URL.revokeObjectURL(url);
        setStatus(`已加载模板：${file.name}`);
      };
      image.onerror = () => {
        URL.revokeObjectURL(url);
        setStatus('模板图片加载失败。');
      };
      image.src = url;
    }

    function outputNameFor(file, index = 0, total = 1) {
      const base = outputNameInput.value.trim();
      if (!base) return '';
      return total > 1 ? `${base}_${index + 1}` : base;
    }

    function buildSegmentMeta() {
      return maskSegments.map((segment, index) => ({
        start: segment.start,
        end: segment.end,
        field: `segment_mask_${index}`
      }));
    }

    function appendCommonForm(form, file, maskBlob, outputName = '') {
      form.append('media', file, file.name);
      form.append('mask', maskBlob, 'mask.png');
      form.append('radius', radius.value);
      form.append('crf', crf.value);
      form.append('model', modelSelect.value);
      form.append('quality', qualityMode.value);
      form.append('output_name', outputName);
      form.append('segments', JSON.stringify(buildSegmentMeta()));
      maskSegments.forEach((segment, index) => {
        form.append(`segment_mask_${index}`, segment.blob, `segment_mask_${index}.png`);
      });
    }

    async function submitJob(file, maskBlob, outputName = '') {
      const form = new FormData();
      appendCommonForm(form, file, maskBlob, outputName);
      const response = await fetch('/process', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || '提交失败');
      return data.job_id;
    }

    function watchJob(jobId, onData = null) {
      return new Promise((resolve, reject) => {
        const tick = async () => {
          try {
            const response = await fetch(`/status/${jobId}`);
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || '状态读取失败');
            if (onData) onData(data);
            if (data.status === 'done') {
              resolve(data);
              return;
            }
            if (data.status === 'error') {
              reject(new Error(data.error || data.message || '处理失败'));
              return;
            }
            setTimeout(tick, 900);
          } catch (error) {
            reject(error);
          }
        };
        tick();
      });
    }

    async function startSingleProcess(maskBlob) {
      const jobId = await submitJob(currentFile, maskBlob, outputNameFor(currentFile));
      currentJobId = jobId;
      const data = await watchJob(jobId, job => {
        setProgress(job.progress || 0);
        if ('processed' in job || 'frame_count' in job) {
          setProgressText(job.processed || 0, job.frame_count || 0);
        }
        setJobStatus(job.message || job.status);
      });
      outputPath.textContent = data.output_path;
      outputPath.classList.remove('hidden');
      setProgress(100);
    }

    async function startBatchProcess(maskBlob) {
      batchRunning = true;
      const total = batchQueue.length;
      for (let index = 0; index < total; index += 1) {
        const item = batchQueue[index];
        updateQueueItem(index, { status: 'active', progress: 0 });
        setStatus(`批量处理中：${index + 1}/${total}`);
        try {
          const jobId = await submitJob(item.file, maskBlob, outputNameFor(item.file, index, total));
          await watchJob(jobId, job => {
            const progress = Math.round(Number(job.progress) || 0);
            updateQueueItem(index, { status: 'active', progress });
            setProgress(Math.round((index * 100 + progress) / total));
            if ('processed' in job || 'frame_count' in job) {
              setProgressText(job.processed || 0, job.frame_count || 0);
            }
            setJobStatus(job.message || job.status);
          });
          updateQueueItem(index, { status: 'done', progress: 100 });
        } catch (error) {
          updateQueueItem(index, { status: 'error', progress: batchQueue[index]?.progress || 0 });
          batchRunning = false;
          throw error;
        }
      }
      batchRunning = false;
      outputPath.textContent = '批量处理完成，文件已保存到输出文件夹。';
      outputPath.classList.remove('hidden');
      setStatus('批量处理完成。');
      setProgress(100);
    }

    async function startProcess() {
      if (!currentFile || batchRunning) return;
      commitEditableShape();
      if (!maskHasPixels() && !maskSegments.length) {
        setStatus('请先涂抹需要去除的水印位置。');
        return;
      }
      startBtn.disabled = true;
      setProgress(0);
      setProgressText(0, 0);
      outputPath.classList.add('hidden');
      currentJobId = '';
      setStatus('正在提交本地任务。');

      try {
        const maskBlob = await canvasToBlob(maskCanvas);
        if (batchQueue.length && currentMediaType === 'video') {
          await startBatchProcess(maskBlob);
        } else {
          await startSingleProcess(maskBlob);
        }
      } catch (error) {
        setStatus(error.message || String(error));
        if (batchRunning) {
          batchRunning = false;
        }
      } finally {
        startBtn.disabled = false;
      }
    }

    startBtn.addEventListener('click', startProcess);
    saveMaskBtn.addEventListener('click', saveMaskTemplate);
    setSegmentBtn.addEventListener('click', setSegmentAroundCurrent);
    addSegmentBtn.addEventListener('click', addCurrentMaskSegment);
    clearAdvancedBtn.addEventListener('click', () => {
      resetAdvancedState();
      setStatus('已清空时间段 mask。');
    });
    loadTemplateBtn.addEventListener('click', () => templateInput.click());
    templateInput.addEventListener('change', () => loadMaskTemplate(templateInput.files[0]));
    openOutputDirBtn.addEventListener('click', async () => {
      try {
        const response = await fetch('/open-output-dir');
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || '打开失败');
        setStatus(`输出文件夹：${data.path}`);
      } catch (error) {
        setStatus(error.message || String(error));
      }
    });
    window.addEventListener('resize', () => {
      if (currentFile && currentMediaType === 'image' && currentImage) resizeCanvases(currentImage.naturalWidth, currentImage.naturalHeight);
      if (currentFile && currentMediaType === 'video' && video.videoWidth) resizeCanvases(video.videoWidth, video.videoHeight);
      const left = parseFloat(queuePanel.style.left) || 18;
      const top = parseFloat(queuePanel.style.top) || 54;
      setQueuePosition(left, top, false);
    });
    initQueueDrag();
    restoreQueuePosition();
    renderQueue();
    refreshModelStatus();
  </script>
</body>
</html>
"""


def safe_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r"[^\w.\-() ]+", "_", name, flags=re.UNICODE).strip()
    return name or "video.mp4"


def safe_stem(name: str, fallback: str = "output") -> str:
    stem = Path(name or "").stem or name or fallback
    stem = re.sub(r"[^\w.\-() ]+", "_", stem, flags=re.UNICODE).strip(" .")
    return stem or fallback


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS


def output_stem(original_name: str, output_name: str | None) -> tuple[str, bool]:
    custom = safe_stem(output_name or "", "")
    if custom:
        return custom, True
    return safe_stem(Path(original_name).stem, "output"), False


def send_json(handler: BaseHTTPRequestHandler, payload: dict, status: int = 200) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def set_job(job_id: str, **updates) -> None:
    with JOBS_LOCK:
        job = JOBS.setdefault(job_id, {})
        job.update(updates)


def get_job(job_id: str) -> dict | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return dict(job) if job else None


def non_clobber(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not create output path for {path}")


def mask_from_png(path: Path, width: int, height: int, allow_empty: bool = False) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError("Could not read mask image.")

    if image.ndim == 3 and image.shape[2] == 4:
        mask = image[:, :, 3]
    elif image.ndim == 3:
        mask = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        mask = image

    if mask.shape[1] != width or mask.shape[0] != height:
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    if not allow_empty and not np.any(mask):
        raise RuntimeError("Mask is empty.")
    return mask


def decode_image_bytes(data: bytes, flags: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(raw, flags)
    if image is None:
        raise RuntimeError("Could not decode image.")
    return image


def mask_from_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 4:
        mask = image[:, :, 3]
    elif image.ndim == 3:
        mask = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        mask = image

    if mask.shape[1] != width or mask.shape[0] != height:
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    return mask


def load_mask_segments(segment_specs: list[dict], width: int, height: int) -> list[dict]:
    segments: list[dict] = []
    for spec in segment_specs:
        try:
            start = max(0.0, float(spec.get("start", 0)))
            end = max(0.0, float(spec.get("end", 0)))
            path = Path(str(spec.get("path", "")))
        except (TypeError, ValueError):
            continue
        if end <= start or not path.exists():
            continue
        mask = mask_from_png(path, width, height, allow_empty=True)
        if not np.any(mask):
            continue
        segments.append({"start": start, "end": end, "mask": mask})
    return sorted(segments, key=lambda item: (item["start"], item["end"]))


def active_mask_at_time(base_mask: np.ndarray, segments: list[dict], timestamp: float) -> np.ndarray | None:
    if not segments:
        return base_mask if np.any(base_mask) else None

    active = [segment["mask"] for segment in segments if segment["start"] <= timestamp < segment["end"]]
    if not active:
        return None
    merged = active[0].copy()
    for mask in active[1:]:
        merged = cv2.bitwise_or(merged, mask)
    return merged if np.any(merged) else None


def normalize_quality(value: str | None) -> str:
    if value in QUALITY_MODES:
        return str(value)
    if value in {None, ""}:
        return "smart"
    raise RuntimeError(f"Unsupported mode: {value}")


def refine_install_hint() -> str:
    return f"请先运行 {REFINE_INSTALL_SCRIPT} 安装精修依赖。"


def refine_status_payload() -> dict:
    missing: list[str] = []
    device = "cpu"
    cuda_name = ""

    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            try:
                cuda_name = torch.cuda.get_device_name(0)
            except Exception:
                cuda_name = "CUDA"
    except Exception:
        missing.append("torch")

    try:
        from PIL import Image  # noqa: F401
    except Exception:
        missing.append("Pillow")

    try:
        from iopaint.model_manager import ModelManager  # noqa: F401
        from iopaint.schema import HDStrategy, LDMSampler, InpaintRequest  # noqa: F401
    except Exception:
        missing.append("iopaint")

    model_exists = LAMA_MODEL_PATH.exists() and LAMA_MODEL_PATH.stat().st_size >= LAMA_MODEL_MIN_BYTES
    dependencies_ready = not missing
    return {
        "ready": dependencies_ready and model_exists,
        "dependencies_ready": dependencies_ready,
        "missing": missing,
        "device": device,
        "cuda_name": cuda_name,
        "model_exists": model_exists,
        "model_path": str(LAMA_MODEL_PATH),
        "model_size_mb": 196,
        "install_script": str(REFINE_INSTALL_SCRIPT),
    }


def propainter_status_payload() -> dict:
    missing: list[str] = []
    device = "cpu"
    cuda_name = ""

    if not PROPAINTER_REPO_DIR.exists() or not PROPAINTER_INFERENCE_SCRIPT.exists():
        missing.append("ProPainter repo")

    missing_weights = [
        name
        for name, min_bytes in PROPAINTER_WEIGHT_FILES.items()
        if not (PROPAINTER_WEIGHTS_DIR / name).exists()
        or (PROPAINTER_WEIGHTS_DIR / name).stat().st_size < min_bytes
    ]
    if missing_weights:
        missing.append("weights: " + "、".join(missing_weights))

    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            try:
                cuda_name = torch.cuda.get_device_name(0)
            except Exception:
                cuda_name = "CUDA"
    except Exception:
        missing.append("torch")

    for module_name in ["torchvision", "cv2", "imageio", "numpy", "PIL", "scipy", "skimage"]:
        try:
            __import__(module_name)
        except Exception:
            missing.append(module_name)

    return {
        "ready": not missing,
        "missing": missing,
        "device": device,
        "cuda_name": cuda_name,
        "repo_dir": str(PROPAINTER_REPO_DIR),
        "weights_dir": str(PROPAINTER_WEIGHTS_DIR),
        "install_script": str(PROPAINTER_INSTALL_SCRIPT),
    }


def model_unavailable_reason(refine_status: dict) -> str:
    if not refine_status.get("dependencies_ready"):
        missing = "、".join(refine_status.get("missing") or []) or "依赖"
        return f"缺少 {missing}"
    if not refine_status.get("model_exists"):
        return f"LaMA 模型未下载，运行 bat\\{LAMA_DOWNLOAD_SCRIPT.name}"
    return "模型未就绪"


def model_status_payload() -> dict:
    refine_status: dict | None = None
    models: list[dict] = []
    specs_by_id = {item["id"]: item for item in model_specs_payload()}

    for spec in MODEL_SPECS:
        item = dict(specs_by_id[spec.id])
        available = False
        reason = ""
        device = ""
        detail: dict = {}

        if spec.id == "opencv_smart":
            available = True
            reason = "内置模型，无需安装"
            device = "CPU"
        elif spec.id == "lama":
            if refine_status is None:
                refine_status = refine_status_payload()
            available = bool(refine_status.get("ready"))
            reason = "LaMA 环境已就绪" if available else model_unavailable_reason(refine_status)
            device = "GPU/CUDA" if refine_status.get("device") == "cuda" else "CPU"
            detail = {
                "missing": refine_status.get("missing", []),
                "model_exists": refine_status.get("model_exists", False),
                "model_path": refine_status.get("model_path", ""),
                "model_size_mb": refine_status.get("model_size_mb", 196),
                "cuda_name": refine_status.get("cuda_name", ""),
            }
        elif spec.id == "propainter":
            propainter_status = propainter_status_payload()
            available = bool(propainter_status.get("ready"))
            missing = "、".join(propainter_status.get("missing") or [])
            reason = "ProPainter 环境已就绪" if available else f"缺少 {missing or '依赖'}，运行 bat\\{PROPAINTER_INSTALL_SCRIPT.name}"
            device = "GPU/CUDA" if propainter_status.get("device") == "cuda" else "CPU"
            detail = {
                "missing": propainter_status.get("missing", []),
                "repo_dir": propainter_status.get("repo_dir", ""),
                "weights_dir": propainter_status.get("weights_dir", ""),
                "cuda_name": propainter_status.get("cuda_name", ""),
            }
        elif spec.id == "sd_inpaint":
            reason = "接口已预留，处理引擎和模型文件尚未接入"
            device = "GPU"
            detail = {"model_dir": str(MODELS_DIR / "sd_inpaint")}

        item.update({
            "available": available,
            "reason": reason,
            "device": device,
            **detail,
        })
        models.append(item)

    return {"models": models}


def normalize_model_id(value: str | None, quality: str | None) -> str:
    spec = get_model_spec(value)
    if spec is not None:
        return spec.id
    return model_for_quality(quality).id


def ensure_model_available(model_id: str, quality: str) -> None:
    spec = get_model_spec(model_id)
    if spec is None:
        raise RuntimeError(f"Unsupported model: {model_id}")
    allowed_modes = {mode.value for mode in spec.modes}
    if quality not in allowed_modes:
        raise RuntimeError(f"{spec.label} 不支持当前模式：{quality}")

    status = next(
        (item for item in model_status_payload()["models"] if item["id"] == spec.id),
        None,
    )
    if not status or not status.get("available"):
        reason = status.get("reason") if status else "模型未注册"
        raise RuntimeError(f"{spec.label} 当前不可用：{reason}")

    if quality not in {"smart", "refine", "refine_pro", "propainter_video"}:
        raise RuntimeError(f"{spec.label} 的处理接口已预留，但当前版本尚未接入。")


def download_lama_model_direct() -> None:
    LAMA_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = LAMA_MODEL_PATH.with_suffix(".pt.download")
    urlretrieve(LAMA_MODEL_URL, tmp_path)
    if not tmp_path.exists() or tmp_path.stat().st_size < LAMA_MODEL_MIN_BYTES:
        raise RuntimeError("LaMA 模型下载不完整。")
    tmp_path.replace(LAMA_MODEL_PATH)


def load_lama_model_manager():
    global LAMA_MODEL_MANAGER
    with LAMA_MODEL_LOCK:
        if LAMA_MODEL_MANAGER is not None:
            return LAMA_MODEL_MANAGER

        try:
            import torch
            from iopaint.model_manager import ModelManager
        except ImportError as exc:
            raise RuntimeError(
                "精修模式需要 iopaint/torch/Pillow 等 LaMA 依赖。当前环境未安装，先使用智能填充，"
                f"或运行安装脚本后再试。{refine_install_hint()}"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if not LAMA_MODEL_PATH.exists() or LAMA_MODEL_PATH.stat().st_size < LAMA_MODEL_MIN_BYTES:
            raise RuntimeError(f"LaMA 模型未下载，请先运行 {LAMA_DOWNLOAD_SCRIPT}。")

        try:
            LAMA_MODEL_MANAGER = ModelManager(name="lama", device=device)
        except NotImplementedError as exc:
            if "Unsupported model: lama" not in str(exc):
                raise
            raise RuntimeError(
                "当前 iopaint 环境未识别 LaMA 模型。请先运行 "
                f"{LAMA_DOWNLOAD_SCRIPT}，如果仍失败再重新运行 {REFINE_INSTALL_SCRIPT}。"
            ) from exc

        return LAMA_MODEL_MANAGER


def lama_inpaint_frame(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return frame

    try:
        from iopaint.schema import HDStrategy, LDMSampler, InpaintRequest as Config
    except ImportError as exc:
        raise RuntimeError("精修模式需要 iopaint。当前环境未安装，请先使用智能填充。") from exc

    model_manager = load_lama_model_manager()
    config = Config(
        ldm_steps=50,
        ldm_sampler=LDMSampler.ddim,
        hd_strategy=HDStrategy.CROP,
        hd_strategy_crop_margin=64,
        hd_strategy_crop_trigger_size=800,
        hd_strategy_resize_limit=1600,
    )
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = model_manager(image_rgb, mask, config)
    if result.dtype in [np.float64, np.float32]:
        result = np.clip(result, 0, 255).astype(np.uint8)
    if result.ndim == 3 and result.shape[2] >= 3:
        return result[:, :, :3]
    return frame


def odd_kernel_size(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 else value + 1


def refine_pro_scale_from_shape(shape: tuple[int, ...]) -> float:
    return max(shape[:2]) / 1080.0


def refine_pro_scale(frame: np.ndarray) -> float:
    return refine_pro_scale_from_shape(frame.shape)


def refine_pro_prepare_mask(mask: np.ndarray, frame_shape: tuple[int, ...]) -> np.ndarray:
    """Make the user mask safer for model repair: close holes and cover thin edges."""
    scale = max(0.6, refine_pro_scale_from_shape(frame_shape))
    close_size = odd_kernel_size(round(5 * scale))
    dilate_size = odd_kernel_size(round(9 * scale))
    iterations = 2 if max(frame_shape[:2]) >= 1080 else 1

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    binary = cv2.dilate(binary, dilate_kernel, iterations=iterations)
    return binary


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    points = cv2.findNonZero(np.where(mask > 0, 255, 0).astype(np.uint8))
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return x, y, x + w, y + h


def expand_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    margin: int,
    min_size: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    target_w = max(x2 - x1 + margin * 2, min_size)
    target_h = max(y2 - y1 + margin * 2, min_size)

    left = cx - target_w // 2
    top = cy - target_h // 2
    right = left + target_w
    bottom = top + target_h

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > width:
        left -= right - width
        right = width
    if bottom > height:
        top -= bottom - height
        bottom = height

    return max(0, left), max(0, top), min(width, right), min(height, bottom)


def pad_to_multiple(
    frame: np.ndarray,
    mask: np.ndarray,
    multiple: int = 8,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    height, width = frame.shape[:2]
    pad_bottom = (multiple - height % multiple) % multiple
    pad_right = (multiple - width % multiple) % multiple
    if not pad_bottom and not pad_right:
        return frame, mask, height, width
    padded_frame = cv2.copyMakeBorder(frame, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT_101)
    padded_mask = cv2.copyMakeBorder(mask, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=0)
    return padded_frame, padded_mask, height, width


def feather_alpha(mask: np.ndarray, sigma: float) -> np.ndarray:
    alpha = np.where(mask > 0, 1.0, 0.0).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)
    max_value = float(alpha.max())
    if max_value > 0:
        alpha = alpha / max_value
    return np.clip(alpha, 0.0, 1.0)


def temporal_strength_for_crop(
    current_crop: np.ndarray,
    previous_crop: np.ndarray | None,
    alpha: np.ndarray,
) -> float:
    if previous_crop is None or previous_crop.shape != current_crop.shape:
        return 0.0
    stable_area = alpha < 0.08
    if not np.any(stable_area):
        return 0.12
    diff = np.abs(
        current_crop[stable_area].astype(np.int16) - previous_crop[stable_area].astype(np.int16)
    )
    motion = float(diff.mean()) if diff.size else 0.0
    if motion < 6:
        return 0.24
    if motion < 14:
        return 0.14
    if motion < 24:
        return 0.06
    return 0.0


def smart_scale_from_shape(shape: tuple[int, ...]) -> float:
    return max(shape[:2]) / 1080.0


def smart_prepare_mask(mask: np.ndarray, frame_shape: tuple[int, ...], radius: int) -> np.ndarray:
    scale = max(0.55, smart_scale_from_shape(frame_shape))
    radius = max(1, int(radius))
    close_size = odd_kernel_size(round(max(3, radius * 1.6 * scale)))
    dilate_size = odd_kernel_size(round(max(3, radius * 2.2 * scale)))

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return cv2.dilate(binary, dilate_kernel, iterations=1)


def smart_reference_ring(mask: np.ndarray, radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    inner_size = odd_kernel_size(max(3, radius * 2 + 1))
    outer_size = odd_kernel_size(max(inner_size + 2, radius * 8 + 9))
    inner_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inner_size, inner_size))
    outer_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outer_size, outer_size))
    inner = cv2.dilate(mask, inner_kernel, iterations=1)
    outer = cv2.dilate(mask, outer_kernel, iterations=1)
    return cv2.subtract(outer, inner)


def smart_color_match(
    source: np.ndarray,
    repaired: np.ndarray,
    mask: np.ndarray,
    radius: int,
) -> np.ndarray:
    ring = smart_reference_ring(mask, radius)
    if cv2.countNonZero(ring) < 80 or cv2.countNonZero(mask) < 4:
        return repaired

    target_mean, target_std = cv2.meanStdDev(source, mask=ring)
    source_mean, source_std = cv2.meanStdDev(repaired, mask=mask)
    target_mean = target_mean.reshape(1, 1, 3).astype(np.float32)
    source_mean = source_mean.reshape(1, 1, 3).astype(np.float32)
    target_std = np.maximum(target_std.reshape(1, 1, 3).astype(np.float32), 1.0)
    source_std = np.maximum(source_std.reshape(1, 1, 3).astype(np.float32), 1.0)

    # Keep the correction gentle: inpaint already estimates structure; this only removes color cast at seams.
    std_ratio = np.clip(target_std / source_std, 0.75, 1.25)
    std_ratio = 1.0 + (std_ratio - 1.0) * 0.35
    mean_shift = (target_mean - source_mean) * 0.55

    corrected = repaired.astype(np.float32)
    region = mask > 0
    corrected_region = (corrected[region] - source_mean.reshape(3)) * std_ratio.reshape(3)
    corrected_region = corrected_region + source_mean.reshape(3) + mean_shift.reshape(3)
    corrected[region] = corrected_region
    return np.clip(corrected, 0, 255).astype(np.uint8)


def smart_inpaint_frame(
    frame: np.ndarray,
    mask: np.ndarray,
    radius: int,
    previous_frame: np.ndarray | None = None,
) -> np.ndarray:
    if not np.any(mask):
        return frame

    height, width = frame.shape[:2]
    prepared_mask = smart_prepare_mask(mask, frame.shape, radius)
    bbox = mask_bbox(prepared_mask)
    if bbox is None:
        return frame

    scale = max(0.55, smart_scale_from_shape(frame.shape))
    margin = max(36, round((radius * 10 + 42) * scale))
    min_size = max(96, round(180 * scale))
    x1, y1, x2, y2 = expand_bbox(bbox, width, height, margin, min_size)

    crop = frame[y1:y2, x1:x2]
    crop_mask = prepared_mask[y1:y2, x1:x2]
    inpaint_radius = max(3, min(24, int(round(radius * 1.8))))
    telea = cv2.inpaint(crop, crop_mask, inpaint_radius, cv2.INPAINT_TELEA)
    navier = cv2.inpaint(crop, crop_mask, min(24, inpaint_radius + 2), cv2.INPAINT_NS)
    repaired = cv2.addWeighted(telea, 0.68, navier, 0.32, 0)
    repaired = smart_color_match(crop, repaired, crop_mask, radius)

    alpha = feather_alpha(crop_mask, sigma=max(3.0, 2.2 * inpaint_radius * scale))
    if previous_frame is not None and previous_frame.shape == frame.shape:
        previous_crop = previous_frame[y1:y2, x1:x2]
        strength = temporal_strength_for_crop(crop, previous_crop, alpha)
        if strength > 0:
            temporal_alpha = (alpha * min(strength, 0.18))[..., None]
            repaired = (
                repaired.astype(np.float32) * (1.0 - temporal_alpha)
                + previous_crop.astype(np.float32) * temporal_alpha
            ).astype(np.uint8)

    alpha_3 = alpha[..., None]
    blended = (
        crop.astype(np.float32) * (1.0 - alpha_3)
        + repaired.astype(np.float32) * alpha_3
    ).astype(np.uint8)
    fixed = frame.copy()
    fixed[y1:y2, x1:x2] = blended
    return np.ascontiguousarray(fixed)


def lama_inpaint_frame_pro(
    frame: np.ndarray,
    mask: np.ndarray,
    previous_frame: np.ndarray | None = None,
) -> np.ndarray:
    if not np.any(mask):
        return frame

    height, width = frame.shape[:2]
    prepared_mask = refine_pro_prepare_mask(mask, frame.shape)
    bbox = mask_bbox(prepared_mask)
    if bbox is None:
        return frame

    scale = max(0.6, refine_pro_scale(frame))
    margin = max(96, round(180 * scale))
    min_size = max(192, round(320 * scale))
    x1, y1, x2, y2 = expand_bbox(bbox, width, height, margin, min_size)

    crop = frame[y1:y2, x1:x2]
    crop_mask = prepared_mask[y1:y2, x1:x2]
    padded_crop, padded_mask, crop_h, crop_w = pad_to_multiple(crop, crop_mask, multiple=8)
    repaired = lama_inpaint_frame(padded_crop, padded_mask)[:crop_h, :crop_w]
    if repaired.shape[:2] != crop.shape[:2]:
        repaired = cv2.resize(repaired, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)

    alpha = feather_alpha(crop_mask, sigma=max(5.0, 11.0 * scale))
    if previous_frame is not None and previous_frame.shape == frame.shape:
        previous_crop = previous_frame[y1:y2, x1:x2]
        strength = temporal_strength_for_crop(crop, previous_crop, alpha)
        if strength > 0:
            temporal_alpha = (alpha * strength)[..., None]
            repaired = (
                repaired.astype(np.float32) * (1.0 - temporal_alpha)
                + previous_crop.astype(np.float32) * temporal_alpha
            ).astype(np.uint8)

    alpha_3 = alpha[..., None]
    blended = (
        crop.astype(np.float32) * (1.0 - alpha_3)
        + repaired.astype(np.float32) * alpha_3
    ).astype(np.uint8)
    fixed = frame.copy()
    fixed[y1:y2, x1:x2] = blended
    return np.ascontiguousarray(fixed)


def open_in_file_manager(path: Path) -> None:
    if os.name == "nt":
        if path.is_dir():
            subprocess.Popen(["explorer", str(path)])
        else:
            subprocess.Popen(["explorer", f"/select,{path}"])
    else:
        opener = shutil.which("xdg-open") or shutil.which("open")
        if opener:
            subprocess.Popen([opener, str(path if path.is_dir() else path.parent)])


def load_output_dir_config() -> None:
    global OUTPUT_DIR, OUTPUT_DIR_CHOSEN
    try:
        if not OUTPUT_CONFIG.exists():
            return
        data = json.loads(OUTPUT_CONFIG.read_text(encoding="utf-8"))
        path = Path(str(data.get("output_dir", ""))).expanduser()
        if path:
            OUTPUT_DIR = path
            OUTPUT_DIR_CHOSEN = True
    except Exception:
        OUTPUT_DIR = DEFAULT_OUTPUT_DIR
        OUTPUT_DIR_CHOSEN = False


def save_output_dir_config(path: Path) -> None:
    OUTPUT_CONFIG.write_text(
        json.dumps({"output_dir": str(path)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def choose_output_dir() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            title="选择去水印结果保存文件夹",
            initialdir=str(OUTPUT_DIR if OUTPUT_DIR.exists() else DEFAULT_OUTPUT_DIR.parent),
            mustexist=True,
        )
        root.destroy()
        if not selected:
            return None
        return Path(selected)
    except Exception:
        return None


def ensure_output_dir(prompt_if_needed: bool = False) -> Path:
    global OUTPUT_DIR, OUTPUT_DIR_CHOSEN
    if prompt_if_needed and not OUTPUT_DIR_CHOSEN:
        selected = choose_output_dir()
        if selected is None:
            raise RuntimeError("未选择输出文件夹。")
        OUTPUT_DIR = selected
        OUTPUT_DIR_CHOSEN = True
        save_output_dir_config(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def output_path_for(output_dir: Path, original_name: str, output_name: str | None, suffix: str) -> Path:
    stem, has_custom = output_stem(original_name, output_name)
    final_stem = stem if has_custom else f"{stem}_ui_inpaint"
    return non_clobber(output_dir / f"{final_stem}{suffix}")


def read_image(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError("Cannot open image.")
    alpha = None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3].copy()
        image = image[:, :, :3]
    elif image.ndim == 3 and image.shape[2] >= 3:
        image = image[:, :, :3]
    else:
        raise RuntimeError("Unsupported image format.")
    return np.ascontiguousarray(image), alpha


def image_output_suffix(original_name: str) -> str:
    suffix = Path(original_name).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".webp", ".png"}:
        return suffix
    return ".png"


def write_image(path: Path, image: np.ndarray, alpha: np.ndarray | None = None) -> None:
    suffix = path.suffix.lower()
    output = image
    if alpha is not None and suffix == ".png":
        output = cv2.merge([image[:, :, 0], image[:, :, 1], image[:, :, 2], alpha])
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif suffix == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, 95]
    ok, encoded = cv2.imencode(suffix if suffix else ".png", output, params)
    if not ok:
        raise RuntimeError("Could not encode output image.")
    encoded.tofile(str(path))


def repair_frame(
    frame: np.ndarray,
    mask: np.ndarray,
    radius: int,
    quality: str,
    previous_frame: np.ndarray | None = None,
) -> np.ndarray:
    if quality == "smart":
        return smart_inpaint_frame(frame, mask, radius, previous_frame)
    if quality == "refine_pro":
        return lama_inpaint_frame_pro(frame, mask, previous_frame)
    if quality == "refine":
        return lama_inpaint_frame(frame, mask)
    raise RuntimeError(f"Unsupported mode: {quality}")


def ffmpeg_writer(output_path: Path, input_path: Path, width: int, height: int, fps: float, crf: int) -> subprocess.Popen:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("Cannot find ffmpeg. Put ffmpeg.exe next to this program or install FFmpeg in PATH.")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-c:a",
        "copy",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def write_mask_png(path: Path, mask: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", np.where(mask > 0, 255, 0).astype(np.uint8))
    if not ok:
        raise RuntimeError("Could not encode mask image.")
    encoded.tofile(str(path))


def prepare_propainter_mask_input(
    job_id: str,
    media_path: Path,
    mask_path: Path,
    segment_specs: list[dict],
) -> Path:
    if not segment_specs:
        return mask_path

    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video for ProPainter mask preparation.")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        base_mask = mask_from_png(mask_path, width, height, allow_empty=True)
        segments = load_mask_segments(segment_specs, width, height)
        if not np.any(base_mask) and not segments:
            raise RuntimeError("Mask is empty.")

        mask_dir = mask_path.parent / "propainter_masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        processed = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            timestamp = processed / fps if fps > 0 else 0.0
            active = active_mask_at_time(base_mask, segments, timestamp)
            if active is None:
                active = np.zeros((height, width), dtype=np.uint8)
            write_mask_png(mask_dir / f"{processed:08d}.png", active)
            processed += 1
            if frame_count and processed % 30 == 0:
                set_job(
                    job_id,
                    progress=min(5, int(processed / frame_count * 5)),
                    message=f"正在准备 ProPainter 时间段 mask：{processed}/{frame_count} 帧",
                    processed=processed,
                    frame_count=frame_count,
                )

        if processed == 0:
            raise RuntimeError("Video has no readable frames.")
        return mask_dir
    finally:
        cap.release()


def prepare_propainter_frame_input(job_id: str, media_path: Path) -> tuple[Path, int]:
    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video for ProPainter frame preparation.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_dir = media_path.parent / "propainter_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)

        processed = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise RuntimeError("Could not encode ProPainter input frame.")
            encoded.tofile(str(frame_dir / f"{processed:08d}.png"))
            processed += 1
            if frame_count and processed % 30 == 0:
                set_job(
                    job_id,
                    progress=min(5, int(processed / frame_count * 5)),
                    message=f"正在准备 ProPainter 输入帧：{processed}/{frame_count} 帧",
                    processed=processed,
                    frame_count=frame_count,
                )

        if processed == 0:
            raise RuntimeError("Video has no readable frames.")
        return frame_dir, max(1, int(round(fps)))
    finally:
        cap.release()


def find_propainter_result(output_dir: Path) -> Path:
    candidates = sorted(
        output_dir.rglob("inpaint_out.mp4"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    mp4_candidates = sorted(
        output_dir.rglob("*.mp4"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if mp4_candidates:
        return mp4_candidates[0]
    raise RuntimeError("ProPainter finished but no output video was found.")


def mux_video_with_original_audio(video_path: Path, input_path: Path, output_path: Path) -> None:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        shutil.copyfile(video_path, output_path)
        return

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        shutil.copyfile(video_path, output_path)


def run_propainter_video(
    job_id: str,
    media_path: Path,
    mask_path: Path,
    original_name: str,
    output_name: str,
    segment_specs: list[dict],
) -> Path:
    status = propainter_status_payload()
    if not status.get("ready"):
        missing = "、".join(status.get("missing") or []) or "依赖"
        raise RuntimeError(f"ProPainter 当前不可用：缺少 {missing}。请运行 {PROPAINTER_INSTALL_SCRIPT}。")

    output_dir = ensure_output_dir(False)
    final_output = output_path_for(output_dir, original_name, output_name, ".mp4")
    run_output_dir = mask_path.parent / "propainter_output"
    run_output_dir.mkdir(parents=True, exist_ok=True)
    propainter_video, save_fps = prepare_propainter_frame_input(job_id, media_path)
    propainter_mask = prepare_propainter_mask_input(job_id, media_path, mask_path, segment_specs)

    set_job(
        job_id,
        status="running",
        progress=8,
        message="正在运行 ProPainter 视频时序修复；这一步可能会比较久。",
        processed=0,
        frame_count=0,
    )

    cmd = [
        sys.executable,
        str(PROPAINTER_INFERENCE_SCRIPT),
        "--video",
        str(propainter_video),
        "--mask",
        str(propainter_mask),
        "--output",
        str(run_output_dir),
        "--save_fps",
        str(save_fps),
    ]
    try:
        import torch

        if torch.cuda.is_available():
            cmd.append("--fp16")
    except Exception:
        pass

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROPAINTER_REPO_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        cmd,
        cwd=str(PROPAINTER_REPO_DIR),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError("ProPainter 处理失败。" + (f"详情：{detail[-1600:]}" if detail else ""))

    repaired_video = find_propainter_result(run_output_dir)
    set_job(job_id, progress=96, message="正在合成输出视频。")
    mux_video_with_original_audio(repaired_video, media_path, final_output)
    return final_output


def process_job(
    job_id: str,
    media_path: Path,
    mask_path: Path,
    original_name: str,
    radius: int,
    crf: int,
    model_id: str,
    quality: str,
    output_name: str = "",
    segment_specs: list[dict] | None = None,
) -> None:
    cap = None
    proc = None
    try:
        quality = normalize_quality(quality)
        model_id = normalize_model_id(model_id, quality)
        ensure_model_available(model_id, quality)
        segment_specs = segment_specs or []
        output_dir = ensure_output_dir(False)

        if is_image_file(media_path):
            if quality in PROPAINTER_MODES:
                raise RuntimeError("ProPainter 只支持视频文件。")
            set_job(job_id, status="running", progress=0, message="正在读取图片。", processed=0, frame_count=1)
            frame, alpha = read_image(media_path)
            height, width = frame.shape[:2]
            mask = mask_from_png(mask_path, width, height, allow_empty=False)
            if quality in REFINE_MODES:
                set_job(
                    job_id,
                    progress=0,
                    message="正在加载 LaMA 精修模型；首次运行可能会下载约 196MB。",
                    processed=0,
                    frame_count=1,
                )
                load_lama_model_manager()
            fixed = repair_frame(frame, mask, radius, quality)
            output_path = output_path_for(output_dir, original_name, output_name, image_output_suffix(original_name))
            write_image(output_path, fixed, alpha)
            set_job(
                job_id,
                status="done",
                progress=100,
                message="处理完成。",
                output_path=str(output_path),
                processed=1,
                frame_count=1,
            )
            return

        if not is_video_file(media_path):
            raise RuntimeError("Unsupported media file.")

        if quality in PROPAINTER_MODES:
            output_path = run_propainter_video(
                job_id,
                media_path,
                mask_path,
                original_name,
                output_name,
                segment_specs,
            )
            set_job(
                job_id,
                status="done",
                progress=100,
                message="ProPainter 处理完成。",
                output_path=str(output_path),
                processed=1,
                frame_count=1,
            )
            return

        set_job(job_id, status="running", progress=0, message="正在读取视频。", processed=0, frame_count=0)
        cap = cv2.VideoCapture(str(media_path))
        if not cap.isOpened():
            raise RuntimeError("Cannot open video.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError("Could not read video dimensions.")
        set_job(job_id, processed=0, frame_count=frame_count)

        mask = mask_from_png(mask_path, width, height, allow_empty=bool(segment_specs))
        segments = load_mask_segments(segment_specs, width, height)
        if not np.any(mask) and not segments:
            raise RuntimeError("Mask is empty.")
        if quality in REFINE_MODES:
            set_job(
                job_id,
                progress=0,
                message="正在加载 LaMA 精修模型；首次运行可能会下载约 196MB。",
                processed=0,
                frame_count=frame_count,
            )
            load_lama_model_manager()

        output_path = output_path_for(output_dir, original_name, output_name, ".mp4")
        proc = ffmpeg_writer(output_path, media_path, width, height, fps, crf)
        assert proc.stdin is not None

        processed = 0
        last_update = 0.0
        temporal_previous: np.ndarray | None = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = processed / fps if fps > 0 else 0.0
            active_mask = active_mask_at_time(mask, segments, timestamp)
            if active_mask is None:
                fixed = frame
                temporal_previous = None
            else:
                fixed = repair_frame(frame, active_mask, radius, quality, temporal_previous)
            if active_mask is not None and quality in {"smart", "refine_pro"}:
                temporal_previous = fixed.copy()
            proc.stdin.write(fixed.tobytes())
            processed += 1
            now = time.time()
            if now - last_update > 0.35:
                progress = int(processed / frame_count * 98) if frame_count else 0
                set_job(
                    job_id,
                    progress=progress,
                    message=f"处理中：{processed}/{frame_count or '?'} 帧",
                    processed=processed,
                    frame_count=frame_count,
                )
                last_update = now

        cap.release()
        cap = None
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        proc = None
        if ret != 0:
            raise RuntimeError(stderr.strip() or f"FFmpeg failed with exit code {ret}")

        set_job(
            job_id,
            status="done",
            progress=100,
            message="处理完成。",
            output_path=str(output_path),
            processed=processed,
            frame_count=frame_count,
        )
    except Exception as exc:
        set_job(job_id, status="error", progress=0, message=f"处理失败：{exc}", error=str(exc))
    finally:
        try:
            if cap is not None:
                cap.release()
            if proc is not None and proc.poll() is None:
                proc.kill()
            media_path.unlink(missing_ok=True)
            mask_path.unlink(missing_ok=True)
            for spec in segment_specs or []:
                path = Path(str(spec.get("path", "")))
                if path.exists():
                    path.unlink(missing_ok=True)
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    server_version = "WatermarkUI/1.0"

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            data = HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/refine-status":
            send_json(self, refine_status_payload())
            return

        if self.path == "/models-status":
            send_json(self, model_status_payload())
            return

        if self.path.startswith("/status/"):
            job_id = unquote(self.path.split("/status/", 1)[1].split("?", 1)[0])
            job = get_job(job_id)
            if not job:
                send_json(self, {"error": "Job not found."}, 404)
                return
            send_json(self, job)
            return

        if self.path == "/open-output-dir":
            try:
                output_dir = ensure_output_dir(True)
                open_in_file_manager(output_dir)
                send_json(self, {"ok": True, "path": str(output_dir)})
            except Exception as exc:
                send_json(self, {"error": str(exc)}, 500)
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if self.path == "/save-mask":
            self.handle_save_mask()
            return

        if self.path != "/process":
            self.send_error(404, "Not found")
            return

        try:
            ctype, pdict = cgi.parse_header(self.headers.get("Content-Type", ""))
            if ctype != "multipart/form-data":
                raise RuntimeError("Expected multipart/form-data.")
            pdict["boundary"] = bytes(pdict["boundary"], "utf-8")
            pdict["CONTENT-LENGTH"] = int(self.headers.get("Content-Length", "0"))
            form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
            })

            media_item = form["media"] if "media" in form else (form["video"] if "video" in form else None)
            mask_item = form["mask"] if "mask" in form else None
            if media_item is None or not getattr(media_item, "file", None):
                raise RuntimeError("Media file is missing.")
            if mask_item is None or not getattr(mask_item, "file", None):
                raise RuntimeError("Mask file is missing.")

            job_id = uuid.uuid4().hex
            job_dir = TMP_DIR / job_id
            job_dir.mkdir(parents=True, exist_ok=True)

            original_name = safe_filename(media_item.filename or "media")
            media_path = job_dir / original_name
            mask_path = job_dir / "mask.png"

            with media_path.open("wb") as out:
                shutil.copyfileobj(media_item.file, out)
            with mask_path.open("wb") as out:
                shutil.copyfileobj(mask_item.file, out)

            segment_specs: list[dict] = []
            try:
                raw_segments = json.loads(form.getfirst("segments", "[]"))
                if not isinstance(raw_segments, list):
                    raw_segments = []
            except json.JSONDecodeError:
                raw_segments = []

            for index, segment in enumerate(raw_segments[:200]):
                if not isinstance(segment, dict):
                    continue
                field = str(segment.get("field", f"segment_mask_{index}"))
                if field not in form:
                    continue
                segment_item = form[field]
                if isinstance(segment_item, list):
                    segment_item = segment_item[0] if segment_item else None
                if segment_item is None or not getattr(segment_item, "file", None):
                    continue
                segment_path = job_dir / f"segment_mask_{index}.png"
                with segment_path.open("wb") as out:
                    shutil.copyfileobj(segment_item.file, out)
                segment_specs.append({
                    "start": segment.get("start", 0),
                    "end": segment.get("end", 0),
                    "path": str(segment_path),
                })

            radius = max(1, min(12, int(form.getfirst("radius", "4"))))
            crf = max(12, min(32, int(form.getfirst("crf", "20"))))
            quality = normalize_quality(form.getfirst("quality", "smart"))
            model_id = normalize_model_id(form.getfirst("model", ""), quality)
            output_name = form.getfirst("output_name", "")

            set_job(job_id, status="queued", progress=0, message="任务已创建。", processed=0, frame_count=0)
            thread = threading.Thread(
                target=process_job,
                args=(job_id, media_path, mask_path, original_name, radius, crf, model_id, quality, output_name, segment_specs),
                daemon=True,
            )
            thread.start()
            send_json(self, {"job_id": job_id})
        except Exception as exc:
            send_json(self, {"error": str(exc)}, 400)

    def handle_save_mask(self) -> None:
        try:
            ctype, _ = cgi.parse_header(self.headers.get("Content-Type", ""))
            if ctype != "multipart/form-data":
                raise RuntimeError("Expected multipart/form-data.")
            form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
            })
            mask_item = form["mask"] if "mask" in form else None
            if mask_item is None or not getattr(mask_item, "file", None):
                raise RuntimeError("Mask file is missing.")

            data = mask_item.file.read()
            image = decode_image_bytes(data, cv2.IMREAD_UNCHANGED)
            if image.size == 0:
                raise RuntimeError("Mask image is empty.")

            original_name = safe_filename(form.getfirst("name", "mask"))
            stem = Path(original_name).stem or "mask"
            template_dir = ensure_output_dir(False) / "mask_templates"
            template_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            mask_path = template_dir / f"{stem}_mask_{stamp}.png"
            meta_path = template_dir / f"{stem}_mask_{stamp}.json"

            mask_path.write_bytes(data)
            meta = {
                "source": original_name,
                "width": form.getfirst("width", ""),
                "height": form.getfirst("height", ""),
                "created_at": stamp,
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            send_json(self, {"ok": True, "path": str(mask_path)})
        except Exception as exc:
            send_json(self, {"error": str(exc)}, 400)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local watermark inpaint UI.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host. Use 0.0.0.0 for LAN access.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Preferred port.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    return parser.parse_args()


def local_ipv4_addresses() -> list[str]:
    addresses: set[str] = set()
    try:
        hostname = socket.gethostname()
        for addr in socket.gethostbyname_ex(hostname)[2]:
            if addr and not addr.startswith("127."):
                addresses.add(addr)
    except OSError:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            addr = sock.getsockname()[0]
            if addr and not addr.startswith("127."):
                addresses.add(addr)
    except OSError:
        pass

    return sorted(addresses)


def create_server(host: str, port: int) -> tuple[ThreadingHTTPServer, int]:
    server = None
    selected_port = port
    for candidate in range(port, port + 40):
        try:
            server = ThreadingHTTPServer((host, candidate), Handler)
            selected_port = candidate
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError("Could not bind local UI server port.")
    return server, selected_port


def access_urls(host: str, port: int) -> tuple[str, list[str]]:
    open_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    local_url = f"http://{open_host}:{port}"
    lan_urls: list[str] = []
    if host in {"0.0.0.0", "::", ""}:
        lan_urls = [f"http://{addr}:{port}" for addr in local_ipv4_addresses()]
    elif not host.startswith("127."):
        lan_urls = [f"http://{host}:{port}"]
    return local_url, lan_urls


def main() -> None:
    args = parse_args()
    load_output_dir_config()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    ensure_output_dir(False)
    if not find_ffmpeg():
        print("WARNING: ffmpeg was not found. Put ffmpeg.exe next to this program or install FFmpeg in PATH.")

    server, port = create_server(args.host, args.port)
    url, lan_urls = access_urls(args.host, port)

    print(f"Local UI: {url}")
    if args.host in {"0.0.0.0", "::", ""}:
        print("LAN access enabled. Use only on a trusted network.")
        if lan_urls:
            print("LAN URLs:")
            for lan_url in lan_urls:
                print("  ", lan_url)
        else:
            print("No LAN IPv4 address detected. Run 'ipconfig' to find your IPv4 address.")
    print("Output folder:", OUTPUT_DIR)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")


if __name__ == "__main__":
    main()
