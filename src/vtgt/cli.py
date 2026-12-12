"""Unified CLI for VTGT research benchmarks and custom image search application."""
from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from vtgt.application.search_engine import VTGTSearchEngine
from vtgt.config import VTGTConfig, load_dotenv
from vtgt.data.feature_store import FeatureStore
from vtgt.data.vg_coco import ManifestRecord, assign_splits, load_manifest, merge_vg_and_coco, save_manifest
from vtgt.evaluation.reranker import TwoStageEvaluator
from vtgt.extractors.blip2_local import BLIP2LocalFeatureExtractor, HuggingFaceBlip2Backbone
from vtgt.extractors.dummy import (
    DummyResNetBackbone,
    DummySceneGraphBackend,
    DummyTextLMBackbone,
    DummyVisualTextBackbone,
)
from vtgt.extractors.resnet import ResNetVisualExtractor
from vtgt.extractors.scene_graph import EGTRAdapterBackend, GroqVLMSceneGraphBackend, PrecomputedSceneGraphBackend
from vtgt.extractors.sentence_lm import SentenceLMEncoder, SentenceTransformerBackbone
from vtgt.groq_pool.cache import GroqContextCache
from vtgt.groq_pool.key_pool import GroqKeyPool
from vtgt.groq_pool.vlm_client import GroqTripletContextExtractor
from vtgt.models.vtgt_net import VTGTModel
from vtgt.schemas import SceneGraphRecord
from vtgt.training.trainer import VTGTTrainer, load_vtgt_checkpoint

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _load_cfg(args: argparse.Namespace) -> VTGTConfig:
    configs = [Path(p) for p in getattr(args, "config", None) or []]
    cfg = VTGTConfig.from_yamls(configs) if configs else VTGTConfig()
    overrides = {}
    if getattr(args, "feature_mode", None):
        overrides["feature_mode"] = args.feature_mode
    if getattr(args, "local_encoder", None):
        overrides["local_encoder_type"] = args.local_encoder
    if getattr(args, "pooling", None):
        overrides["pooling_type"] = args.pooling
    if getattr(args, "no_graph_transform", False):
        overrides["use_graph_transform"] = False
    if getattr(args, "link_ratio", None) is not None:
        overrides["link_ratio_pct"] = float(args.link_ratio)
    if getattr(args, "epochs", None) is not None:
        overrides["max_epochs"] = int(args.epochs)
    if getattr(args, "batch_size", None) is not None:
        overrides["batch_size"] = int(args.batch_size)
    if getattr(args, "gallery_scope", None):
        overrides["gallery_scope"] = args.gallery_scope
    return cfg.replace(**overrides) if overrides else cfg


def _make_resnet_extractor(backbone_mode: str, device: str) -> ResNetVisualExtractor:
    if backbone_mode == "dummy":
        return ResNetVisualExtractor(device="cpu", backbone=DummyResNetBackbone())
    return ResNetVisualExtractor(device=device)


def _make_local_extractor(backbone_mode: str, cfg: VTGTConfig, device: str) -> BLIP2LocalFeatureExtractor:
    if backbone_mode == "dummy":
        return BLIP2LocalFeatureExtractor(DummyVisualTextBackbone(), cfg.max_objects, cfg.max_triplets)
    return BLIP2LocalFeatureExtractor(
        HuggingFaceBlip2Backbone(cfg.blip2_model_id, device=device), cfg.max_objects, cfg.max_triplets
    )


def _make_lm_encoder(backbone_mode: str, cfg: VTGTConfig, device: str) -> SentenceLMEncoder:
    if backbone_mode == "dummy":
        return SentenceLMEncoder(DummyTextLMBackbone())
    return SentenceLMEncoder(SentenceTransformerBackbone(cfg.sentence_model_id, device=device))


def _make_sgg(sgg_backend: str, args: argparse.Namespace, cfg: VTGTConfig):
    if sgg_backend == "dummy":
        return DummySceneGraphBackend()
    if sgg_backend == "precomputed":
        if not getattr(args, "sg_json", None):
            raise ValueError("--sg-json is required when --sgg-backend=precomputed")
        return PrecomputedSceneGraphBackend(Path(args.sg_json), cfg.max_objects, cfg.max_triplets)
    if sgg_backend == "egtr":
        if not getattr(args, "egtr_dir", None):
            raise ValueError("--egtr-dir is required when --sgg-backend=egtr")
        return EGTRAdapterBackend(Path(args.egtr_dir), cfg.max_objects, cfg.max_triplets)
    if sgg_backend == "groq":
        load_dotenv()
        pool = GroqKeyPool(cfg.resolve_groq_api_keys())
        return GroqVLMSceneGraphBackend(
            pool, model=cfg.groq_model, max_objects=cfg.max_objects, max_triplets=cfg.max_triplets,
            max_image_side=cfg.max_image_side, jpeg_quality=cfg.jpeg_quality,
        )
    raise ValueError(f"Unsupported --sgg-backend={sgg_backend!r}")


def _cmd_prepare_vg_coco(args: argparse.Namespace) -> int:
    records = merge_vg_and_coco(
        Path(args.vg_image_data),
        [Path(p) for p in args.coco_captions],
        [Path(p) for p in args.image_roots],
        seed=args.seed,
    )
    out_manifest = Path(args.output_dir) / "manifest.jsonl"
    save_manifest(records, out_manifest)
    print(f"Prepared {len(records)} VG-COCO records -> {out_manifest}")
    return 0


def _cmd_create_demo_dataset(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    n = max(6, int(args.num_images))
    palettes = [
        ((210, 40, 40), "A red skateboarder riding fast on a sunny city street."),
        ((40, 190, 60), "Two people playing frisbee in a bright green grassy park."),
        ((45, 95, 220), "A child flying a colorful kite over the blue ocean beach."),
    ]
    ids = [f"demo_{i:04d}" for i in range(n)]
    splits = assign_splits(ids, seed=args.seed)
    records: list[ManifestRecord] = []
    for i, img_id in enumerate(ids):
        color, caption = palettes[i % len(palettes)]
        c = tuple(min(255, max(0, ch + (i % 4) * 5)) for ch in color)
        img_path = img_dir / f"{img_id}.jpg"
        Image.new("RGB", (96, 96), color=c).save(img_path)
        records.append(ManifestRecord(img_id, str(img_path), [caption], splits[img_id]))
    save_manifest(records, out_dir / "manifest.jsonl")
    print(f"Created {n} synthetic demo images in {out_dir}")
    return 0


def _cmd_extract_local(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    work = Path(args.work_dir)
    records = load_manifest(work / "manifest.jsonl")
    store = FeatureStore(work / "features")
    sgg_name = args.sgg_backend or ("dummy" if args.backbone == "dummy" else "precomputed")
    sgg = _make_sgg(sgg_name, args, cfg)

    ids = [r.image_id for r in records]
    paths = [Path(r.image_path) for r in records]
    captions = [r.captions for r in records]

    # Sequential backbone execution to keep peak VRAM low on consumer GPUs
    local_ext = _make_local_extractor(args.backbone, cfg, args.device)
    sg_dump: dict[str, dict] = {}
    for rec in records:
        sg = sgg.generate(rec.image_id, Path(rec.image_path))
        sg_dump[rec.image_id] = sg.to_dict()
        if not store.has_bundle(rec.image_id) or args.overwrite:
            bundle = local_ext.extract_bundle(Path(rec.image_path), sg)
            store.save_bundle(bundle)
    (work / "scene_graphs.json").write_text(json.dumps(sg_dump, ensure_ascii=False), encoding="utf-8")

    blip_cap_embs = (
        None
        if args.backbone == "dummy"
        else SentenceLMEncoder(
            type("_BlipTextAdapter", (), {"encode": lambda self, texts: local_ext.backbone.encode_texts(texts)})()
        ).encode_multi_captions(captions)
    )
    del local_ext
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    resnet_ext = _make_resnet_extractor(args.backbone, args.device)
    resnet_embs = resnet_ext.extract_paths(paths, batch_size=args.batch_size)
    store.save_embeddings("resnet", ids, resnet_embs)
    del resnet_ext
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lm_ext = _make_lm_encoder(args.backbone, cfg, args.device)
    sbert_embs = lm_ext.encode_multi_captions(captions)
    store.save_embeddings("sbert_captions", ids, sbert_embs)
    store.save_embeddings("blip2_captions", ids, sbert_embs if blip_cap_embs is None else blip_cap_embs)
    print(f"Extracted local, ResNet, and caption features for {len(records)} images -> {work / 'features'}")
    return 0


def _cmd_extract_global(args: argparse.Namespace) -> int:
    load_dotenv()
    cfg = _load_cfg(args)
    work = Path(args.work_dir)
    records = load_manifest(work / "manifest.jsonl", split=args.split)
    sg_raw = json.loads((work / "scene_graphs.json").read_text(encoding="utf-8-sig"))
    store = FeatureStore(work / "features")

    keys = cfg.resolve_groq_api_keys()
    pool = GroqKeyPool(keys)
    cache = GroqContextCache(work / "groq_context_cache.sqlite")
    vlm = GroqTripletContextExtractor(
        pool, cache, model=cfg.groq_model, max_image_side=cfg.max_image_side,
        jpeg_quality=cfg.jpeg_quality, max_attempts=cfg.groq_max_attempts,
    )
    lm_ext = _make_lm_encoder(args.backbone, cfg, args.device)

    items = [
        (Path(r.image_path), SceneGraphRecord.from_dict(sg_raw[r.image_id], image_id=r.image_id))
        for r in records
        if r.image_id in sg_raw
    ]
    contexts_by_id = asyncio.run(vlm.extract_batch(items, concurrency=cfg.groq_concurrency))
    for img_id, ctxs in contexts_by_id.items():
        g_feats = lm_ext.encode_triplet_contexts(ctxs)
        store.set_global_features(img_id, g_feats)
    cache.close()
    print(f"Extracted global VLM contexts for {len(contexts_by_id)} images using {pool.num_keys} Groq key(s).")
    return 0


def _select_by_ids(all_ids: list[str], tensor: torch.Tensor, target_ids: list[str]) -> torch.Tensor:
    pos = {img_id: idx for idx, img_id in enumerate(all_ids)}
    indices = [pos[img_id] for img_id in target_ids]
    return tensor[indices]


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    work = Path(args.work_dir)
    store = FeatureStore(work / "features")
    train_recs = load_manifest(work / "manifest.jsonl", split="train")
    val_recs = load_manifest(work / "manifest.jsonl", split="val")
    if len(train_recs) < 2 or len(val_recs) < 2:
        raise ValueError("Need at least 2 train and 2 val images to train with triplet sampling.")

    train_bundles = [store.load_bundle(r.image_id) for r in train_recs]
    val_bundles = [store.load_bundle(r.image_id) for r in val_recs]
    cap_ids, cap_tensor = store.load_embeddings("blip2_captions")
    train_caps = _select_by_ids(cap_ids, cap_tensor, [r.image_id for r in train_recs])
    val_caps = _select_by_ids(cap_ids, cap_tensor, [r.image_id for r in val_recs])

    sample = train_bundles[0]
    d_img = int(sample.obj_features.shape[1])
    d_txt = int(sample.rel_features.shape[1])
    d_global = int(sample.global_features.shape[1]) if sample.global_features is not None else 0

    model = VTGTModel(cfg, d_img=d_img, d_txt=d_txt, d_global=d_global)
    trainer = VTGTTrainer(model, cfg, device=args.device)
    ckpt = Path(args.checkpoint) if args.checkpoint else work / "checkpoints" / "best_vtgt.pt"
    result = trainer.fit(train_bundles, train_caps, val_bundles, val_caps, ckpt)
    print(
        f"Training finished in {result.epochs_ran} epochs | best_val_loss={result.best_val_loss:.4f} "
        f"(epoch {result.best_epoch}) -> {result.checkpoint_path}"
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    work = Path(args.work_dir)
    store = FeatureStore(work / "features")
    ckpt = Path(args.checkpoint) if args.checkpoint else work / "checkpoints" / "best_vtgt.pt"
    model, loaded_cfg = load_vtgt_checkpoint(ckpt, device=args.device)
    trainer = VTGTTrainer(model, loaded_cfg, device=args.device)

    test_recs = load_manifest(work / "manifest.jsonl", split="test")
    gallery_recs = load_manifest(work / "manifest.jsonl") if cfg.gallery_scope == "all" else test_recs

    res_ids, res_all = store.load_embeddings("resnet")
    sbt_ids, sbt_all = store.load_embeddings("sbert_captions")

    q_ids = [r.image_id for r in test_recs]
    g_ids = [r.image_id for r in gallery_recs]
    q_vtgt = trainer.encode_bundles([store.load_bundle(i) for i in q_ids], batch_size=cfg.batch_size)
    g_vtgt = q_vtgt if g_ids == q_ids else trainer.encode_bundles([store.load_bundle(i) for i in g_ids], batch_size=cfg.batch_size)

    evaluator = TwoStageEvaluator(
        ks=tuple(cfg.eval_ks), stage1_top_m=cfg.stage1_top_m, relevance_threshold=cfg.relevance_threshold
    )
    report = evaluator.evaluate(
        q_ids, _select_by_ids(res_ids, res_all, q_ids), q_vtgt, _select_by_ids(sbt_ids, sbt_all, q_ids),
        g_ids, _select_by_ids(res_ids, res_all, g_ids), g_vtgt, _select_by_ids(sbt_ids, sbt_all, g_ids),
    )
    out_path = Path(args.output) if args.output else work / "eval_report.json"
    out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(f"Evaluation ({report.num_queries} queries, scope={cfg.gallery_scope}) -> {out_path}")
    print(json.dumps(asdict(report), indent=2))
    return 0


def _build_search_engine(args: argparse.Namespace) -> VTGTSearchEngine:
    model, cfg = load_vtgt_checkpoint(Path(args.checkpoint), device=args.device)
    sgg_name = args.sgg_backend or ("dummy" if args.backbone == "dummy" else "groq")
    resnet_ext = _make_resnet_extractor(args.backbone, args.device)
    local_ext = _make_local_extractor(args.backbone, cfg, args.device)
    sgg = _make_sgg(sgg_name, args, cfg)

    vlm = None
    lm_ext = None
    if cfg.use_graph_transform and cfg.feature_mode in {"full", "global_only"}:
        load_dotenv()
        pool = GroqKeyPool(cfg.resolve_groq_api_keys())
        cache = GroqContextCache(Path(args.index_path).with_suffix(".groq_cache.sqlite"))
        vlm = GroqTripletContextExtractor(pool, cache, model=cfg.groq_model)
        lm_ext = _make_lm_encoder(args.backbone, cfg, args.device)
    return VTGTSearchEngine(model, resnet_ext, sgg, local_ext, global_extractor=vlm, lm_encoder=lm_ext, device=args.device)


def _cmd_index(args: argparse.Namespace) -> int:
    img_dir = Path(args.image_dir)
    paths = sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
    engine = _build_search_engine(args)
    engine.index_images(paths, Path(args.index_path))
    print(f"Indexed {len(paths)} images -> {args.index_path}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    engine = _build_search_engine(args)
    engine.load_index(Path(args.index_path))
    hits, q_triplets = engine.search(Path(args.query_image), top_k=args.top_k, stage1_top_m=args.stage1_top_m)
    print(f"Query: {args.query_image}")
    print("Query Top Triplets:", ", ".join(f"{t} ({w:.3f})" for t, w in q_triplets))
    for rank, h in enumerate(hits, start=1):
        trip_str = ", ".join(f"{t} ({w:.3f})" for t, w in h.top_triplets)
        print(f"#{rank} {h.image_path} | VTGT score={h.score:.4f} (ResNet={h.stage1_score:.4f}) | Top Triplets: {trip_str}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vtgt", description="VTGT scene-graph image retrieval CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-vg-coco", help="Merge raw VG + MS-COCO JSONs into a 7:2:1 manifest.jsonl")
    p_prep.add_argument("--vg-image-data", required=True)
    p_prep.add_argument("--coco-captions", nargs="+", required=True)
    p_prep.add_argument("--image-roots", nargs="+", required=True)
    p_prep.add_argument("--output-dir", required=True)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.set_defaults(func=_cmd_prepare_vg_coco)

    p_demo = sub.add_parser("create-demo-dataset", help="Create a synthetic mini-dataset for offline smoke tests")
    p_demo.add_argument("--output-dir", required=True)
    p_demo.add_argument("--num-images", type=int, default=18)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=_cmd_create_demo_dataset)

    p_loc = sub.add_parser("extract-local", help="Extract scene graphs, unique-object BLIP-2, ResNet, and captions")
    p_loc.add_argument("--work-dir", required=True)
    p_loc.add_argument("--config", nargs="*", default=[])
    p_loc.add_argument("--backbone", choices=["pretrained", "dummy"], default="pretrained")
    p_loc.add_argument("--sgg-backend", choices=["precomputed", "egtr", "groq", "dummy"], default=None)
    p_loc.add_argument("--sg-json", default=None)
    p_loc.add_argument("--egtr-dir", default=None)
    p_loc.add_argument("--batch-size", type=int, default=32)
    p_loc.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_loc.add_argument("--overwrite", action="store_true")
    p_loc.set_defaults(func=_cmd_extract_local)

    p_glob = sub.add_parser("extract-global", help="Extract VLM global triplet contexts via 3-key Groq pool")
    p_glob.add_argument("--work-dir", required=True)
    p_glob.add_argument("--config", nargs="*", default=[])
    p_glob.add_argument("--split", choices=["train", "val", "test"], default=None)
    p_glob.add_argument("--backbone", choices=["pretrained", "dummy"], default="pretrained")
    p_glob.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_glob.set_defaults(func=_cmd_extract_global)

    p_tr = sub.add_parser("train", help="Train VTGTModel with Extreme Triplet Loss")
    p_tr.add_argument("--work-dir", required=True)
    p_tr.add_argument("--config", nargs="*", default=[])
    p_tr.add_argument("--checkpoint", default=None)
    p_tr.add_argument("--feature-mode", choices=["full", "local_only", "global_only"], default=None)
    p_tr.add_argument("--local-encoder", choices=["gru", "avg", "mlp"], default=None)
    p_tr.add_argument("--pooling", choices=["attention", "max", "avg", "bbox"], default=None)
    p_tr.add_argument("--no-graph-transform", action="store_true")
    p_tr.add_argument("--link-ratio", type=float, default=None)
    p_tr.add_argument("--epochs", type=int, default=None)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("evaluate", help="Run 2-stage ResNet-152 top-100 -> VTGT re-ranking evaluation")
    p_ev.add_argument("--work-dir", required=True)
    p_ev.add_argument("--config", nargs="*", default=[])
    p_ev.add_argument("--checkpoint", default=None)
    p_ev.add_argument("--feature-mode", choices=["full", "local_only", "global_only"], default=None)
    p_ev.add_argument("--gallery-scope", choices=["test", "all"], default=None)
    p_ev.add_argument("--output", default=None)
    p_ev.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_ev.set_defaults(func=_cmd_evaluate)

    p_idx = sub.add_parser("index", help="Index a custom directory of images for VTGT search")
    p_idx.add_argument("--image-dir", required=True)
    p_idx.add_argument("--checkpoint", required=True)
    p_idx.add_argument("--index-path", required=True)
    p_idx.add_argument("--backbone", choices=["pretrained", "dummy"], default="pretrained")
    p_idx.add_argument("--sgg-backend", choices=["precomputed", "egtr", "groq", "dummy"], default=None)
    p_idx.add_argument("--sg-json", default=None)
    p_idx.add_argument("--egtr-dir", default=None)
    p_idx.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_idx.set_defaults(func=_cmd_index)

    p_srch = sub.add_parser("search", help="Search an indexed image collection with a query image")
    p_srch.add_argument("--query-image", required=True)
    p_srch.add_argument("--checkpoint", required=True)
    p_srch.add_argument("--index-path", required=True)
    p_srch.add_argument("--top-k", type=int, default=5)
    p_srch.add_argument("--stage1-top-m", type=int, default=100)
    p_srch.add_argument("--backbone", choices=["pretrained", "dummy"], default="pretrained")
    p_srch.add_argument("--sgg-backend", choices=["precomputed", "egtr", "groq", "dummy"], default=None)
    p_srch.add_argument("--sg-json", default=None)
    p_srch.add_argument("--egtr-dir", default=None)
    p_srch.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_srch.set_defaults(func=_cmd_search)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
