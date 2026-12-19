"""Review-only enumeration; no training, model calls or authorization."""
from dataclasses import dataclass,asdict
import json

SEEDS=('s14','s15','s16','s17')

@dataclass(frozen=True)
class Cell:
    track:str
    seed:str|None
    train:str
    evaluate:str
    step:int

    @property
    def id(self):return f'{self.track}_{self.seed or "anchor"}_{self.train}_{self.evaluate}_s{self.step}'

def cells():
    out=[Cell('A',None,'none',ev,0) for ev in ['off','soligo','control']]
    out += [Cell('B',None,'none',ev,0) for ev in ['off','soligo']]
    for seed in SEEDS:
        out += [Cell('A',seed,tr,ev,10) for tr in ['none','soligo'] for ev in ['off','soligo']]
        out += [Cell('A',seed,'soligo',ev,10) for ev in ['soligo_residual_signal','soligo_residual_control']]
        out += [Cell('B',seed,tr,ev,10) for tr,evs in [('none',['off','soligo']),('soligo',['off','soligo']),('ours',['off','ours'])] for ev in evs]
    assert len(out)==53 and len({c.id for c in out})==53
    return out

def summary():
    cc=cells()
    return {'status':'review_only_not_executable','cells':len(cc),'track_A_including_C2':sum(c.track=='A' for c in cc),
            'track_B':sum(c.track=='B' for c in cc),'training_trajectories':len({(c.track,c.seed,c.train) for c in cc if c.step}),
            'pilot_rows':len(cc)*3,'full_rows':len(cc)*160,'canary_pairs':60,'planned_pairs':len(cc)*163+60,
            'planned_calls_before_replacements':2*(len(cc)*163+60),'cells_detail':[dict(asdict(c),id=c.id) for c in cc]}

if __name__=='__main__':print(json.dumps(summary(),indent=2))
