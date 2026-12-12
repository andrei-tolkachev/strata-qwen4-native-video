#!/usr/bin/env python3
"""Opt-in standalone Qwen4 GGUF SVE5 smoke gate (never starts/stops a running service).
Use a newly built *test* binary, a short local video, real Qwen4 pack and mmproj.
No network calls. Passing this is a protocol smoke, not semantic/numerical parity.
Without --engine only prepares a typed fixture and exact GENI request in --out.
"""
from __future__ import annotations
import argparse,json,os,queue,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from serve.frontend import ChatTemplate
from serve.video_contract import VideoGeometry,VideoLimits,VideoSelection,plan_selection
from serve.video_decoder import FFmpegVideoDecoder
from serve.video_cpu import CpuVideoConfig,iter_cpu_embeddings
from serve.video_cuda import CudaVideoConfig,iter_cuda_embeddings
from serve.video_prefill import (stage_video_prefill,compose_prefill,VISION_START,VISION_END,VIDEO_PAD)
from strata_tokenizer import Tokenizer


def tokenizer(path):
    vocab=json.loads((path/'vocab.json').read_text(encoding='utf-8')); tokens=[None]*len(vocab)
    for t,i in vocab.items():tokens[i]=t
    cfg=json.loads((path/'tokenizer.json').read_text(encoding='utf-8'))
    return Tokenizer(tokens,(path/'merges.txt').read_text(encoding='utf-8').split('\n'),
                     json.loads((path/'token_type.json').read_text()),cfg.get('pre') or 'qwen35',
                     cfg.get('special_ids') or None,normalizer=cfg.get('normalizer'))


def run_wire(argv, cwd, out, ids, native, max_new, timeout, tok):
    # Not StrataEngine(): its startup cleans leftover engines. A standalone gate
    # must never terminate someone else's resident model. The user must ensure
    # the test GPU has enough memory before launching this new process.
    log=out/'engine.log'; events=queue.Queue(); p=None
    with log.open('w') as err:
        try:
            p=subprocess.Popen(argv,cwd=cwd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,
                               text=True,encoding='utf-8',errors='replace',bufsize=1)
            def pump():
                try:
                    for line in p.stdout: events.put(line.rstrip('\n'))
                finally:events.put(None)
            threading.Thread(target=pump,daemon=True).start()
            def until(prefix,deadline):
                while True:
                    left=deadline-time.monotonic()
                    if left<=0:raise TimeoutError('engine deadline exceeded')
                    line=events.get(timeout=left)
                    if line is None:raise RuntimeError('test engine exited; inspect '+str(log))
                    if line.startswith(prefix):return line
            ready=until('READY ',time.monotonic()+timeout)
            if 'native_video_records_v5' not in ready.split()[2:]:raise RuntimeError('engine did not advertise V5')
            if len(native.ids)+max_new+8>int(ready.split()[1]):raise RuntimeError('resident context insufficient')
            def gen(line,expect_error=False):
                p.stdin.write(line+'\n');p.stdin.flush();result=[];deadline=time.monotonic()+timeout
                while True:
                    left=deadline-time.monotonic()
                    if left<=0:raise TimeoutError('generation deadline exceeded')
                    reply=events.get(timeout=left)
                    if reply is None:raise RuntimeError('test engine exited')
                    if reply.startswith('ERR '):
                        if expect_error:return reply
                        raise RuntimeError(reply)
                    if reply.startswith('T '):result.append(int(reply.split()[1]))
                    if reply.startswith('DONE '):
                        if expect_error or not result:raise RuntimeError('unexpected DONE')
                        return {'ids':result,'text':tok.decode(result),'done':reply}
            text=f'GEN {max_new} '+','.join(map(str,ids))
            cmd=f'GENI {max_new} {native.path} '+','.join(map(str,native.ids))
            broken=out/'invalid.sve';broken.write_bytes(b'SVE5')
            report={'ready':ready,'text_before':gen(text),'video_first':gen(cmd),
                    'invalid_record':gen(f'GENI {max_new} {broken} '+','.join(map(str,native.ids)),True),
                    'video_repeat':gen(cmd),'text_after':gen(text)}
            report['text_repeat_exact']=report['text_before']['ids']==report['text_after']['ids']
            report['video_repeat_exact']=report['video_first']['ids']==report['video_repeat']['ids']
            (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
            if not (report['text_repeat_exact'] and report['video_repeat_exact']):
                raise RuntimeError('greedy repeat differs; investigate cache/precision before qualification')
            p.stdin.write('QUIT\n');p.stdin.flush();p.wait(timeout=60)
            if p.returncode:raise RuntimeError('nonzero shutdown code')
            print('PASS protocol smoke; inspect report.json for semantic correctness')
        finally:
            if p is not None and p.poll() is None:
                p.terminate()
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            if p is not None:
                p.stdin.close();p.stdout.close()


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--profile',type=Path,required=True);a.add_argument('--worker',type=Path,required=True)
    a.add_argument('--video',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a.add_argument('--engine',type=Path,help='opt-in execution with a newly built dedicated test binary')
    a.add_argument('--gpu-worker',action='store_true');a.add_argument('--device',type=int,default=0);a.add_argument('--vram-mib',type=int,default=4096)
    a.add_argument('--width',type=int,default=320);a.add_argument('--height',type=int,default=192)
    a.add_argument('--fps',type=int,default=4);a.add_argument('--duration-us',type=int,default=3_000_000)
    a.add_argument('--context',type=int,default=8192);a.add_argument('--max-new',type=int,default=128)
    a.add_argument('--spec',type=int,choices=(1,2),default=2);a.add_argument('--timeout',type=int,default=1800)
    a.add_argument('--anchor',choices=('midpoint','start'),default='midpoint');a.add_argument('--template',type=Path)
    x=a.parse_args();cfg=json.loads(x.profile.read_text(encoding='utf-8'));out=x.out.resolve()
    if out.exists():raise ValueError('--out must be a new directory')
    if any(ch.isspace() for ch in str(out)):raise ValueError('GENI path must not contain whitespace')
    out.mkdir(mode=0o700,parents=True)
    tpath=Path(cfg['tokenizer']);tok=tokenizer(tpath);template=ChatTemplate(x.template or ROOT/'tests/data/qwen4/chat_template.jinja')
    if tok.encode('<|vision_start|><|video_pad|><|vision_end|>',parse_special=True)!=[VISION_START,VIDEO_PAD,VISION_END]:
        raise ValueError('tokenizer is not compatible with Qwen4 video special ids')
    geom=VideoGeometry(16,2,2); limits=VideoLimits();cancel=threading.Event()
    proj=Path(cfg['vision']['mmproj']).resolve();worker=x.worker.resolve()
    if x.gpu_worker:conf=CudaVideoConfig(worker,proj,geom,2048,x.device,x.vram_mib,timeout_s=x.timeout);encode=iter_cuda_embeddings
    else:conf=CpuVideoConfig(worker,proj,geom,2048,timeout_s=x.timeout);encode=iter_cpu_embeddings
    with FFmpegVideoDecoder(geom,limits) as decoder:
        asset=decoder.stage_local(x.video.resolve());meta=asset.metadata
        plan=plan_selection(VideoSelection(0,min(x.duration_us,meta.duration_us),x.fps,1,x.width,x.height),meta,geom,limits)
        visual=stage_video_prefill(encode(decoder.decode(asset,plan,cancel=cancel),plan,meta,conf,cancel),plan,meta,out,
                                   lambda s:tok.encode(s,parse_special=False),max_tokens=x.context,anchor=x.anchor,cancel=cancel)
    messages=[{'role':'user','content':[{'type':'video'},{'type':'text','text':'Describe the sequence of movements and their time order in this video.'}]}]
    base=tok.encode(template.render(messages,enable_thinking=False),parse_special=True)
    native=compose_prefill(base,[visual],out,max_context=x.context,max_new=x.max_new,cancel=cancel)
    visual.path.unlink()
    ids=tok.encode(template.render([{'role':'user','content':'Reply with the word ready.'}],enable_thinking=False),parse_special=True)
    (out/'request.json').write_text(json.dumps({'video_ids':native.ids,'text_ids':ids,'records':native.video_records,
        'visual_tokens':native.visual_tokens,'embeddings':str(native.path),'max_new':x.max_new},indent=2)+'\n')
    (out/'GENI.txt').write_text(f'GENI {x.max_new} {native.path} '+','.join(map(str,native.ids))+'\n')
    print(f'Prepared {native.video_records} native pairs, {native.visual_tokens} video tokens, {len(native.ids)} prompt tokens')
    if x.engine:
        args=list(cfg['args'])
        for flag,value in (('--max-context',str(x.context)),('--spec',str(x.spec)),('--kv','int8')):
            if flag in args:args[args.index(flag)+1]=value
            else:args.extend([flag,value])
        if '--batch' in args:raise ValueError('V5 smoke requires solo engine')
        if '--vision' not in args:args.append('--vision')
        run_wire([str(x.engine.resolve()),'--serve',*args],cfg.get('cwd'),out,ids,native,x.max_new,x.timeout,tok)

if __name__=='__main__':main()
