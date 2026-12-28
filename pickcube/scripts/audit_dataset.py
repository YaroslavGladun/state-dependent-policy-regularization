"""Check actual pre-action label alignment and exclusion of privileged inputs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import common as C


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();C.setup(995);root=Path(a.data);meta=json.loads((root/'complete.json').read_text())
    expert=C.load_state(meta['config']['expert']);count=0;max_error=0.;lengths=[]
    for name in meta['shards']:
        path=root/name
        if 'shard_sha256' in meta:assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['shard_sha256'][name]
        q=torch.load(path,map_location='cpu',weights_only=False)
        assert (q['state'][:,0,18]==0).all(), 'Initial grasp must be false after the standard PickCube reset'
        assert q['depth'].shape[2:]==(1,C.IMAGE_SIZE,C.IMAGE_SIZE)
        torch.testing.assert_close(q['proprio'],torch.cat([q['state'][...,:18],q['state'][...,19:29]],-1),rtol=0,atol=0)
        torch.testing.assert_close(q['length'],(q['first_success_step']+5).clamp(max=50),rtol=0,atol=0)
        for t in range(50):
            pred=expert.act(q['state'][:,t].cuda()).cpu();err=(pred-q['action'][:,t]).abs().max().item()
            max_error=max(max_error,err)
        assert torch.isfinite(q['state']).all() and torch.isfinite(q['action']).all()
        count+=len(q['state']);lengths.extend(q['length'].tolist())
    assert count==meta['episodes']
    assert max_error<1e-3, f'Temporal label mismatch: {max_error}'
    C.atomic_json(Path(a.out)/'complete.json',{'complete':True,'episodes_checked':count,
        'max_teacher_action_absolute_error':max_error,'mean_training_length':sum(lengths)/len(lengths),
        'privileged_observation_exclusion_verified':True,'pre_action_alignment_verified':True,
        'initial_grasp_reset_verified':True,
        'dataset_manifest_sha256':hashlib.sha256((root/'complete.json').read_bytes()).hexdigest()})
    print('PASS',count,'episodes; max action error',max_error)


if __name__=='__main__':main()
