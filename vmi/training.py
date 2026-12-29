from pathlib import Path
import copy
import json
import os
import platform
import random
import time
import importlib.metadata
import numpy as np
import torch
from .batches import batches
from .config import digest
from .models import make_model, objective, VMI
from .data import FEATURES
from .evaluation import metrics
from .artifacts import write_json,atomic_destination,dataset_identity

def save_checkpoint(path,value):
    with atomic_destination(path) as temporary: torch.save(value,temporary)

def environment():
    result=dict(python=platform.python_version(),os=platform.platform(),cpu=platform.processor(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cuda=torch.version.cuda,torch=torch.__version__,precision="AMP float16" if torch.cuda.is_available() else "float32")
    result["packages"]={name:importlib.metadata.version(name) for name in ["numpy","pandas","torch","scikit-learn","pandas_market_calendars"]}
    return result

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_num_threads(min(4,os.cpu_count() or 1))

def device_batch(batch,device): return {key:value.to(device) for key,value in batch.items()}

def predict(model,dataset,cfg,device=None):
    device=device or next(model.parameters()).device
    loader=batches(dataset,cfg,False,device)
    model.eval(); logits=[]; diagnostics=[]; gate_off=[]
    with torch.no_grad():
        for batch in loader:
            inputs=device_batch(batch,device)
            out=model(inputs,intervention=True) if isinstance(model,VMI) else model(inputs)
            logits.append(out["logits"].float().cpu().numpy())
            if "gate_off_logits" in out:
                gate_off.append(out["gate_off_logits"].float().cpu().numpy())
            if "gate" in out:
                decoded=torch.stack(out["decoded"])
                violation=((decoded[:,:,:,1]<decoded[:,:,:,0])|(decoded[:,:,:,1]<decoded[:,:,:,3])|
                           (decoded[:,:,:,2]>decoded[:,:,:,0])|(decoded[:,:,:,2]>decoded[:,:,:,3])).float().mean((0,2))
                diagnostics.append(np.stack([out["error"].mean(1).cpu().numpy(),out["disagreement"].mean(1).cpu().numpy(),
                    out["gate"].mean(1).cpu().numpy(),violation.cpu().numpy()],1))
    frame=dataset.manifest.copy()
    if dataset.shuffled:
        frame["visual_symbol"]=dataset.manifest.symbol.iloc[dataset.pairing].to_numpy()
        frame["visual_available_at"]=dataset.manifest.available_at.iloc[dataset.pairing].to_numpy()
        frame["pairing_changed"]=dataset.pairing!=np.arange(len(dataset))
    logits=np.concatenate(logits)
    for k,name in enumerate(["down","flat","up"]): frame[f"logit_{name}"]=logits[:,k]
    if gate_off:
        disabled=np.concatenate(gate_off)
        for k,name in enumerate(["down","flat","up"]): frame[f"gate_off_logit_{name}"]=disabled[:,k]
    if diagnostics:
        diag=np.concatenate(diagnostics)
        for k,name in enumerate(["grounding_mae","render_disagreement","gate_mean","ohlc_violation_rate"]): frame[name]=diag[:,k]
    return frame,logits

def train_model(name,train,validation,cfg,seed,folder,identity,max_epochs_this_call=None):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    ablation=name.removeprefix("vmi_") if name.startswith("vmi_") else "full"
    spec=dict(model=name,seed=seed,learning_rate=cfg.learning_rate,dropout=cfg.dropout,d_model=cfg.d_model,
        epochs=cfg.epochs,patience=cfg.patience,weight_decay=cfg.weight_decay,batch_size=cfg.batch_size,
        effective_batch_size=cfg.effective_batch_size,features=FEATURES,identity=identity,
        scientific_config=cfg.scientific_dict(),train=dataset_identity(train),validation=dataset_identity(validation))
    spec_hash=digest(spec)
    if (folder/"spec.json").exists() and digest(json.loads((folder/"spec.json").read_text()))!=spec_hash:
        raise ValueError("Checkpoint configuration/data/source mismatch; existing spec preserved")
    write_json(folder/"spec.json",spec)
    seed_all(seed); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hog_dim=train[0]["hog"].numel() if train.hog else 0
    model=make_model(name,len(FEATURES),cfg,hog_dim).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg.epochs)
    amp=torch.amp.GradScaler("cuda",enabled=device.type=="cuda",init_scale=1024.)
    best=-1.; start_epoch=0; stale=0; history=[]
    last=folder/"last.pt"; best_path=folder/"best.pt"
    if last.exists():
        # Only load artifacts produced by this project; never load untrusted pickle checkpoints.
        # Optimizer tensors move to their parameter devices on load. RNG state, including
        # CUDA generator state, must remain on CPU when handed back to PyTorch.
        state=torch.load(last,map_location="cpu",weights_only=False)
        if state["spec_hash"]!=spec_hash: raise ValueError("Checkpoint configuration/data/source mismatch")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); amp.load_state_dict(state["amp"])
        best,start_epoch,stale,history=state["best"],state["epoch"]+1,state["stale"],state["history"]
        torch.set_rng_state(state["torch_rng"].cpu()); np.random.set_state(state["numpy_rng"]); random.setstate(state["python_rng"])
        if device.type=="cuda" and state.get("cuda_rng") is not None: torch.cuda.set_rng_state_all(state["cuda_rng"])
    loader=batches(train,cfg,True,device)
    started=time.perf_counter()
    previous_runtime=json.loads((folder/"runtime.json").read_text()) if (folder/"runtime.json").exists() else {}
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats()
    completed_this_call=0
    try:
        for epoch in range(start_epoch,cfg.epochs):
            if stale>=cfg.patience: break
            epoch_started=time.perf_counter()
            model.train(); losses=[]; gradient_norms=[]; overflows=0; processed=0; term_sums={}; gate_samples=[]; error_samples=[]; optimizer.zero_grad(set_to_none=True)
            group_samples=min(cfg.effective_batch_size,len(train)); accumulated=0
            for batch in loader:
                batch=device_batch(batch,device); count=len(batch["y"])
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                    output=model(batch); loss,terms=objective(output,batch,ablation)
                for key,value in terms.items(): term_sums[key]=term_sums.get(key,0)+float(value)*count
                if "gate" in output:
                    gate_samples.extend(output["gate"].detach().mean(1).float().cpu().tolist())
                    error_samples.extend(output["error"].detach().mean(1).float().cpu().tolist())
                if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training objective")
                amp.scale(loss*count/group_samples).backward(); accumulated+=count; processed+=count
                losses.append(float(loss.detach()))
                if accumulated>=group_samples or processed==len(train):
                    amp.unscale_(optimizer)
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    if torch.isfinite(norm): gradient_norms.append(float(norm))
                    elif device.type=="cuda": overflows+=1  # GradScaler skips this update and reduces scale.
                    else: raise FloatingPointError("Nonfinite unscaled CPU gradients")
                    amp.step(optimizer); amp.update(); optimizer.zero_grad(set_to_none=True)
                    accumulated=0; group_samples=min(cfg.effective_batch_size,len(train)-processed)
            if not gradient_norms: raise FloatingPointError("No finite-gradient optimizer updates in this epoch")
            scheduler.step()
            frame,logits=predict(model,validation,cfg,device)
            probability=torch.softmax(torch.tensor(logits),dim=1).numpy()
            score=metrics(frame.y,probability)["macro_f1"]
            history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),validation_macro_f1=score,
                gradient_norm_median=float(np.median(gradient_norms)),gradient_norm_max=float(max(gradient_norms)),
                finite_gradient_updates=len(gradient_norms),amp_overflow_updates=overflows,
                processed_training_samples=processed,epoch_seconds_including_validation=time.perf_counter()-epoch_started,
                loss_terms={key:value/processed for key,value in term_sums.items()},
                gate_quantiles=np.quantile(gate_samples,[0,.25,.5,.75,1]).tolist() if gate_samples else None,
                mean_grounding_mae=float(np.mean(error_samples)) if error_samples else None))
            if score>best:
                best=score; stale=0
                save_checkpoint(best_path,dict(model=model.state_dict(),spec_hash=spec_hash))
            else: stale+=1
            save_checkpoint(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),amp=amp.state_dict(),
                spec_hash=spec_hash,best=best,epoch=epoch,stale=stale,history=history,torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None))
            write_json(folder/"history.json",history)
            print(f"{name} seed={seed} epoch={epoch+1} val_macro_F1={score:.4f}",flush=True)
            completed_this_call+=1
            if max_epochs_this_call is not None and completed_this_call>=max_epochs_this_call: break
    except Exception as exc:
        write_json(folder/"failure.json",dict(type=type(exc).__name__,message=str(exc))); raise
    selected=torch.load(best_path,map_location=device,weights_only=True)
    if selected["spec_hash"]!=spec_hash: raise ValueError("Best checkpoint configuration mismatch")
    model.load_state_dict(selected["model"])
    write_json(folder/"runtime.json",dict(elapsed_seconds=previous_runtime.get("elapsed_seconds",0)+time.perf_counter()-started,
        parameters=sum(p.numel() for p in model.parameters()),invocations=previous_runtime.get("invocations",0)+1,
        peak_gpu_bytes=max(previous_runtime.get("peak_gpu_bytes") or 0,torch.cuda.max_memory_allocated()) if device.type=="cuda" else None,
        environment=environment(),best_validation_macro_f1=best,
        shuffled_pairing_fraction=float((train.pairing!=np.arange(len(train))).mean()) if train.shuffled else None))
    return model

def load_model(name,dataset,cfg,checkpoint,spec_hash):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=make_model(name,len(FEATURES),cfg,dataset[0]["hog"].numel() if dataset.hog else 0).to(device)
    state=torch.load(checkpoint,map_location=device,weights_only=True)
    if state["spec_hash"]!=spec_hash: raise ValueError("Selected checkpoint identity mismatch")
    model.load_state_dict(state["model"]); return model

def benchmark(model,dataset,repetitions=30):
    device=next(model.parameters()).device; model.eval(); times=[]
    with torch.no_grad():
        for index in range(repetitions+5):
            if device.type=="cuda": torch.cuda.synchronize()
            start=time.perf_counter()
            batch={k:v.unsqueeze(0).to(device) for k,v in dataset[index%len(dataset)].items()}
            model(batch)
            if device.type=="cuda": torch.cuda.synchronize()
            if index>=5: times.append((time.perf_counter()-start)*1000)
    return dict(batch_size=1,repetitions=repetitions,warmup=5,median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),
                scope="window transform, rendering, transfer, full model; excludes source IO",environment=environment())
