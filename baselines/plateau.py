"""Observation-training MAE stopping rule, fixed before evaluating new results."""
import math

POLICY={'window_steps':1000,'minimum_steps':5000,'relative_min_improvement':0.001,'patience_windows':5,'maximum_relative_range':0.005,'maximum_steps':50000}

class TrainingPlateau:
    def __init__(self,policy=None):
        self.policy=dict(POLICY if policy is None else policy)
        self.count=0;self.window_sum=0.;self.window_count=0;self.windows=[]
        self.significant_best=None;self.minimum_mean=None;self.bad_windows=0;self.stopped_at=None

    def add(self,iteration,loss):
        if iteration!=self.count+1 or not math.isfinite(loss) or loss<0:raise ValueError('INVALID_TRAINING_LOSS_SEQUENCE')
        self.count=iteration;self.window_sum+=loss;self.window_count+=1
        if self.window_count!=self.policy['window_steps']:return False
        mean=self.window_sum/self.window_count;self.window_sum=0.;self.window_count=0
        self.windows.append({'iteration':iteration,'mean_masked_mae':mean})
        self.minimum_mean=mean if self.minimum_mean is None else min(self.minimum_mean,mean)
        if self.significant_best is None or mean<self.significant_best*(1-self.policy['relative_min_improvement']):
            self.significant_best=mean;self.bad_windows=0
        else:self.bad_windows+=1
        tail=[r['mean_masked_mae'] for r in self.windows[-self.policy['patience_windows']:]]
        denominator=max(self.minimum_mean,1e-12)
        stable=len(tail)==self.policy['patience_windows'] and (max(tail)-min(tail))/denominator<=self.policy['maximum_relative_range'] and mean<=self.minimum_mean+denominator*self.policy['maximum_relative_range']
        stop=iteration>=self.policy['minimum_steps'] and self.bad_windows>=self.policy['patience_windows'] and stable
        if stop:self.stopped_at=iteration
        return stop

    def report(self):
        return {'policy':self.policy,'iteration':self.count,'complete_windows':self.windows,'bad_windows':self.bad_windows,
            'minimum_window_mean':self.minimum_mean,'significant_best':self.significant_best,'stopped_at':self.stopped_at,
            'basis':'Original observed-training masked MAE only; no validation, TEST reference, or reconstruction score consulted.'}
