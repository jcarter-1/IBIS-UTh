"""
IBIS hierarchical stochastic age-depth model, with latent dated depths.
==========

The speleothem contains a series of radiometric dates. Each date has an estimated age, an age uncertainty, a measured depth and, potentially, a depth uncertainty. 


We want to reconstruct the age of the speleothem at every depth, including where we have no radiometric dates. However, rather than fitting a single line through the data, we want to generate a population of statistically plausible age–depth curves.

Every age–depth curve must satisfy three conditions:
*  It should be consistent with the radiometric ages and their uncertainties.
*  Age must increase with depth.
*  Growth rates should be physically plausible and informed by the rest of the speleothem.


(1) We make a grid 
(2) At all grid points we estimate an age.

The grid extends beyond the measured depths where necessary to accommodate their uncertainties, using a five-standard-deviation envelope.

**The grid spacing controls the internal statistical resolution, not the resolution of the final plotted or exported age–depth curve**

For an uninterrupted speleothem, using the depth orientation assumed in this code, deeper material must be older than shallower material.


Complete posterior is proportional to: 

Age_likelihood + Depth information + Growth and top age prior + Hierarchical hyperparameters


"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from scipy.special import expit, ndtri
from scipy.stats import rankdata, norm, halfnorm, lognorm
import matplotlib.pyplot as plt


def _innovations(x, phi, s):
    v = x.copy()
    v[1:] = (x[1:] - phi*x[:-1])/s
    return v


def _summary(x):
    # Get all the percentiles from the data here
    return np.percentile(x, [2.5, 16, 50, 84, 97.5], axis=0)


class _Sampler:
    """Vectorized Metropolis-within-Gibbs on ages, depths and hyperparameters."""
    def __init__(self, model):
        self.m = m = model
        self.g = m.grid
        self.n = len(self.g)
        self.log_dz = np.log(np.diff(self.g))
        self.phi = np.exp(-m.grid_spacing/m.corr_depth)
        self.s = np.sqrt(-np.expm1(-2*m.grid_spacing/m.corr_depth))
        self.h = _innovations(np.ones(self.n-1), self.phi, self.s)
        self.hh = self.h @ self.h
        self.step = np.median(m.obs_sd)
        self.ramp = (self.g-self.g[0])/np.ptp(self.g)
        free = np.flatnonzero(m.depth_sd > 0)
        self.depth_groups = [free[free % 2 == c] for c in range(2)]
        self.local, self.blocks = [], []
        anchors = np.unique(np.r_[0, np.searchsorted(self.g, m.nominal).clip(1, self.n-2), self.n-1]) if self.n > 2 else np.array([0, 1])
        
        # Some fun MCMC trickery in here
        # Chromatic sampling from Gonzalez et al., (2011)
        # Chromatic sampling allows for conditionally independent parameters to be updated
        # simultaneously.
        # This is a sort of vectorized chromatic Metropolis-within-Gibbs sampling.
        for c in range(3):
            k = np.arange(c, self.n, 3)
            if k.size:
                owner = np.zeros(self.n, int)
                owner[k] = np.arange(1, len(k)+1)
                self.local.append((k, self._ownership(owner)))
            j = np.arange(c, len(anchors), 3)
            if j.size:
                k = anchors[j]
                l = anchors[np.maximum(j-1, 0)]
                r = anchors[np.minimum(j+1, len(anchors)-1)]
                owner = np.zeros(self.n, int)
                for i, (a,b,d) in enumerate(zip(l,k,r), 1):
                    owner[a+int(a != b):d+int(b == d)] = i
                node = np.flatnonzero(owner)
                self.blocks.append((k,l,r,node,owner[node]-1,self._ownership(owner)))

    @staticmethod
    def _ownership(owner):
        inc = np.maximum(owner[:-1], owner[1:])
        fac = inc.copy()
        fac[1:] = np.maximum(inc[1:], inc[:-1])
        return owner, fac

    def coords(self, z):
        k = np.clip(np.searchsorted(self.g,z,side='right')-1,0,self.n-2)
        f = (z-self.g[k])/(self.g[k+1]-self.g[k])
        return k[self.m.idx], f[self.m.idx]

    def age_factors(self, t, k, f):
        # Age Likelihood
        # How well does the proposed age-depth relationship fit the measured
        # dates.
        # r = predicted_age - observed age
        r = t[k]+f*(t[k+1]-t[k])-self.m.age
        # ZZ is the Normal log-likelihood
        # this accounts for the assymetry is we
        # consider the right or left side of the age
        # e.g., is age is younger or older than observed.
        ZZ = -0.5*(r/np.where(r<0,self.m.age_error_low,self.m.age_error_high))**2
        return ZZ

    def factors(self, t, k, f, mu, tau):
        # Function for the hierarchical growth prior.
        # Defines how plausible a age-depth relationship is between dated samples.
        ld = np.log(np.diff(t))
        v = _innovations(ld-self.log_dz-mu, self.phi, self.s)
        # Return prior, age_likelihood and top
        return (-0.5*(v/tau)**2-ld, self.age_factors(t,k,f), -0.5*(t[0]/self.m.t0_scale)**2)

    def logp(self, t, z, mu, extra):
        m = self.m
        if (not np.isfinite(t).all() or not np.isfinite(z).all() or
            not np.isfinite(mu) or not np.isfinite(extra) or extra < 0 or
            t[0] < 0 or t[-1] > m.age_ceiling or np.any(np.diff(t)<=0) or
            np.any(np.diff(z)<=0) or z[0]<self.g[0] or z[-1]>self.g[-1] or
            np.any(z[m.depth_sd==0]!=m.nominal[m.depth_sd==0])):
            return -np.inf
        tau = m.tau_floor+extra
        prior, like, top = self.factors(t,*self.coords(z),mu,tau)
        free = m.depth_sd>0
        return float(prior.sum()+like.sum()+top-(self.n-1)*np.log(tau)
                     -0.5*((mu-m.log_ref)/m.mu_log_sd)**2
                     -0.5*(extra/m.tau_prior)**2
                     -0.5*np.sum(((z[free]-m.nominal[free])/m.depth_sd[free])**2))

    def delta(self, tp, ownership, k, f, mu, tau, old, n):
        # A math trick for computational speed here
        # we will use np.bincount to look at changes in log posterior probability
        # in a vectorized way.
        owner, fac = ownership
        new = self.factors(tp,k,f,mu,tau)
        obs_owner = np.maximum(owner[k],owner[k+1])
        d = np.bincount(fac,new[0]-old[0],minlength=n+1)
        d += np.bincount(obs_owner,new[1]-old[1],minlength=n+1)
        d[owner[0]] += new[2]-old[2]
        return d[1:]

    def sweep(self,t,z,mu,extra,scales,rng):
        m = self.m
        tau = m.tau_floor+extra
        count, acc = np.zeros(4), np.zeros(4)
        kobs,fobs = self.coords(z)
        old = self.factors(t,kobs,fobs,mu,tau)
        # Colouring separates all interacting posterior factors.
        for j in rng.permutation(len(self.local)):
            # Randomize the order in which we vist the groupings
            k, owner = self.local[j]
            n = len(k)
            cur = t[k]
            # Find the ages immediation before and after each age we want to change.
            a = np.where(k==0, 0., t[np.maximum(k-1,0)])
            b = np.where(k==self.n-1, m.age_ceiling, t[np.minimum(k+1,self.n-1)])
            # Metropolis-Hastings random move
            # Current position +/- some random stuff
            new = cur + rng.normal(0, scales[0]*self.step, n)
            # Calc Lopq
            logq = np.zeros(n)
            ii = np.flatnonzero((k>0)&(k<self.n-1))
            if ii.size:
                u = (cur[ii] - a[ii])/(b[ii] - a[ii])
                u = np.clip(u, 1e-15, 1-1e-15)
                v = expit(np.log(u)-np.log1p(-u)+ rng.normal(0, scales[0], len(ii)))
                rw = rng.random(len(ii))<.8
                v = np.where(rw,v,rng.random(len(ii)))
                vv = np.clip(v,1e-15,1-1e-15)
                logq[ii] = np.where(rw, np.log(vv) + np.log1p(-vv) - np.log(u) - np.log1p(-u), 0.)
                new[ii] = a[ii]+(b[ii]-a[ii])*v
            valid = (new>a)&(new<b)&np.isfinite(new)
            tp = t.copy(); tp[k] = np.where(valid,new,cur)
            d = self.delta(tp, owner, kobs, fobs, mu, tau, old, n)
            yes = valid&(np.log(rng.random(n))<d+logq)
            t[k[yes]] = new[yes]; count[0]+=n; acc[0]+=yes.sum()
            old = self.factors(t,kobs,fobs,mu,tau)
        # Latent dated depths.
        for j in rng.permutation(2):
            k = self.depth_groups[j]; n = len(k)
            if not n: continue
            cur = z[k]
            sd = m.depth_sd[k]
            new = cur+rng.normal(0, scales[1]*sd)
            a = np.where(k==0, self.g[0], z[np.maximum(k-1,0)])
            b = np.where(k==len(z)-1, self.g[-1], z[np.minimum(k+1,len(z)-1)])
            valid = (new>a) & (new<b)&np.isfinite(new)
            zp = z.copy();
            zp[k] = np.where(valid,new,cur)
            kp,fp = self.coords(zp)
            d = np.bincount(m.idx,self.age_factors(t,kp,fp) - self.age_factors(t,kobs,fobs), minlength=len(z))
            dd = d[k]-.5*(((zp[k]-m.nominal[k])/sd)**2-((cur-m.nominal[k])/sd)**2)
            yes = valid&(np.log(rng.random(n))<dd)
            z[k[yes]]=new[yes]; count[1]+=n; acc[1]+=yes.sum()
            kobs,fobs = self.coords(z)
        old = self.factors(t,kobs,fobs,mu,tau)
        # Stretch/compress contiguous age intervals; include the Jacobian.
        for j in rng.permutation(len(self.blocks)):
            k,l,r,node,group,owner = self.blocks[j]; n = len(k)
            cur = t[k]; new = cur+rng.normal(0,scales[2]*self.step,n)
            valid = (new>=0)&(new<=m.age_ceiling)&((l==k)|(new>t[l]))&((r==k)|(new<t[r]))
            new = np.where(valid,new,cur)
            fl,fr = np.ones(n),np.ones(n)
            il,ir = l<k,r>k
            fl[il] = (new[il]-t[l[il]])/(cur[il]-t[l[il]])
            fr[ir] = (t[r[ir]]-new[ir])/(t[r[ir]]-cur[ir])
            valid &= (fl>0)&(fr>0)
            fl = np.where(valid,fl,1.); fr = np.where(valid,fr,1.)
            new = np.where(valid,new,cur)
            logj = np.maximum(k-l-1,0)*np.log(fl)+np.maximum(r-k-1,0)*np.log(fr)
            tp = t.copy(); g = group; left = node<k[g]; right = node>k[g]
            tp[node[left]] = t[l[g[left]]]+fl[g[left]]*(t[node[left]]-t[l[g[left]]])
            tp[node[right]] = t[r[g[right]]]-fr[g[right]]*(t[r[g[right]]]-t[node[right]])
            tp[k]=new
            bad = np.flatnonzero(np.diff(tp)<=0)
            if bad.size:
                ids=np.maximum(owner[0][bad],owner[0][bad+1]); valid[ids[ids>0]-1]=False
                tp[node[~valid[group]]]=t[node[~valid[group]]]
            d = self.delta(tp,owner,kobs,fobs,mu,tau,old,n)
            yes = valid&(np.log(rng.random(n))<d+logj)
            use = yes[group]; t[node[use]]=tp[node[use]]
            count[2]+=n; acc[2]+=yes.sum()
            old = self.factors(t,kobs,fobs,mu,tau)
        # Global shift or tilt, symmetric proposal.
        amp = rng.normal(0,scales[2]*self.step)
        tp = t+amp*(1. if rng.random()<.5 else self.ramp)
        count[2]+=1
        if tp[0]>=0 and tp[-1]<=m.age_ceiling and np.all(np.diff(tp)>0):
            new = self.factors(tp,kobs,fobs,mu,tau)
            d = sum(np.sum(a-b) for a,b in zip(new,old))
            if np.log(rng.random())<d:
                t=tp; acc[2]+=1
        # Exact conditional update for population mean log age-gradient.
        v = _innovations(np.log(np.diff(t))-self.log_dz,self.phi,self.s)
        prec = self.hh/tau**2+1/m.mu_log_sd**2
        mu = rng.normal(((self.h@v)/tau**2+m.log_ref/m.mu_log_sd**2)/prec,1/np.sqrt(prec))
        # Reflected random walk on the nonnegative part of tau.
        ep = abs(extra+rng.normal(0,scales[3]*.3*m.tau_prior))
        nt = m.tau_floor+ep; vv = v-mu*self.h
        d = -(self.n-1)*np.log(nt/tau)-.5*(vv@vv)*(1/nt**2-1/tau**2)-.5*((ep/m.tau_prior)**2-(extra/m.tau_prior)**2)
        count[3]+=1
        if np.log(rng.random())<d:
            extra=ep; acc[3]+=1
        return t,z,mu,extra,count,acc


class AgeDepthModel:
    """Hierarchical age-depth model. Inputs are arrays, all errors are 1 sigma.

    spacing: internal stochastic grid spacing, NOT plot/output spacing.
    rate_ref: reference AGE gradient (age/depth), default data-derived.
    corr_depth: fixed correlation length in depth units, default median dated gap.
    tau_prior: half-normal scale for log-gradient variation above tau_floor.
    mu_log_sd: Normal prior SD for mean log-gradient.
    """
    def __init__(self, depth, age,
                age_error_low, age_error_high=None, depth_error=None, *,
                 spacing=1., chains=4, iterations=20000,
                 burn_in=5000, thin=5, n_jobs=None, seed=42,
                 rate_ref=None, mu_log_sd=1.5, tau_prior=.6,
                 tau_floor=.15, corr_depth=None):
                 
        depth=np.asarray(depth,float); age=np.asarray(age,float)
        if depth.ndim!=1 or age.shape!=depth.shape or len(depth)<2:
            raise ValueError('Provide matching 1D age and depth arrays.')
            
        def vector(x):
            return np.broadcast_to(np.asarray(x,float),depth.shape).copy()
            
        lo=vector(age_error_low); hi=lo.copy() if age_error_high is None else vector(age_error_high)
        de=vector(0. if depth_error is None else depth_error)
        
        if not all(np.isfinite(a).all() for a in (depth,age,lo,hi,de)) or np.any(de<0) or np.any(lo<0) or np.any(hi<=0) or np.any((lo==0)&(age!=0)):
            raise ValueError('Inputs must be finite; age errors positive (zero lower error allowed at zero age); depth errors nonnegative.')
            
        order=np.argsort(depth,kind='stable')
        
        self.depth, self.age, self.age_error_low, self.age_error_high, self.depth_error = [a[order] for a in (depth,age,np.where(lo==0,hi,lo),hi,de)]
        
        self.age_error_plot=lo[order]
        self.nominal,self.idx=np.unique(self.depth,return_inverse=True)
        
        if len(self.nominal)<2:
            raise ValueError('At least two distinct dated horizons required.')
        self.depth_sd=np.zeros(len(self.nominal))
        
        for k in range(len(self.nominal)):
            e=self.depth_error[self.idx==k]
            if np.all(e>0):
                self.depth_sd[k]=1/np.sqrt(np.sum(1/e**2))
                
        w=1/((self.age_error_low + self.age_error_high)/2)**2
        W=np.bincount(self.idx,weights=w)
        self.obs_mu=np.bincount(self.idx,weights=w*self.age)/W
        self.obs_sd=1/np.sqrt(W)
        span=np.ptp(self.nominal)
        self.rate_ref=float(max(np.ptp(age),np.median(hi))/span if rate_ref is None else rate_ref)
        
        self.mu_log_sd,self.tau_prior,self.tau_floor=map(float,(mu_log_sd,tau_prior,tau_floor))
        
        self.corr_depth=float(np.median(np.diff(self.nominal)) if corr_depth is None else corr_depth)
        
        p=[spacing, self.rate_ref,self.mu_log_sd, self.tau_prior,self.tau_floor, self.corr_depth]
        
        if not np.isfinite(p).all() or min(p)<=0:
            raise ValueError('Spacing and prior scales must be positive and finite.')
            
        self.log_ref=np.log(self.rate_ref)
        
        self.t0_scale= 10*max(np.max(np.abs(age)), np.max(hi), self.rate_ref*span)
        
        self.age_ceiling=float(max(np.max(age)+10*max(np.ptp(age),np.max(hi)), 10*np.max(hi)))
        
        left=np.min(self.nominal-5*self.depth_sd);
        right=np.max(self.nominal+5*self.depth_sd);
        
        self.grid=np.linspace(left, right, int(np.ceil((right-left)/spacing))+1)
        
        self.grid_spacing=float(self.grid[1]-self.grid[0])
        
        self.chains,self.iterations,self.burn_in,self.thin,self.seed=map(int,(chains, iterations, burn_in, thin, seed))
        
        self.n_jobs=self.chains if n_jobs is None else int(n_jobs)
        
        if min(self.chains,self.iterations,self.thin)<1 or self.burn_in<0 or self.seed<0 or self.n_jobs==0 or self.n_jobs<-1:
            raise ValueError('Invalid MCMC settings.')
        self.posterior=None

    def _initial(self,rng):
        z = self.nominal.copy()
        
        fit = isotonic_regression(self.obs_mu+rng.normal(0,.3*self.obs_sd),weights=1/self.obs_sd**2).x
        
        fit = np.maximum(fit,0.)+.02*self.rate_ref*(z-z[0])+.05*np.median(self.obs_sd)
        
        t = np.interp(self.grid,z,fit)
        
        left = self.grid<z[0]; right=self.grid>z[-1]
        
        t[left] = fit[0]+(self.grid[left]-z[0])*min(self.rate_ref,fit[0]/max(2*(z[0]-self.grid[0]),1e-12))
        
        t[right] = fit[-1]+self.rate_ref*(self.grid[right]-z[-1])
        
        if t[-1]>=self.age_ceiling or t[0]<0 or np.any(np.diff(t)<=0):
            # A strictly ordered fallback for unusually inconsistent observations.
            lo=max(0.,min(fit[0],.25*self.age_ceiling))
            hi=min(.99*self.age_ceiling,max(fit[-1], lo+.1*self.age_ceiling))
            t=np.linspace(lo, hi, len(self.grid))
            
        mu=np.mean(np.log(np.diff(t)/np.diff(self.grid)))
        
        return t, z, float(mu), self.tau_prior*rng.uniform(.5, 1.5)

    def _chain(self,c,progress=False):
        # Grab some random seeds
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,c]))
        
        kernel = _Sampler(self);
        t, z, mu, extra=self._initial(rng)
        
        if not np.isfinite(kernel.logp(t,z,mu,extra)):
            raise ValueError('Nonfinite initial posterior.')
        scales = np.ones(4);
        ct = np.zeros(4);
        ac = np.zeros(4);
        count = np.zeros(4);
        acc = np.zeros(4)
        
        n = (self.iterations+self.thin-1)//self.thin
        T = np.empty((n,len(self.grid)));
        Z = np.empty((n,len(z)));
        H = np.empty((n,3)); j=0
        
        seq = range(self.burn_in+self.iterations)
        
        if progress:
            try:
                from tqdm.auto import tqdm
                seq = tqdm(
                    range(self.burn_in + self.iterations),
                    desc=f"Chain {c + 1}",
                    unit="sweep",
                    dynamic_ncols=True,
                    leave=True,
                    mininterval=0.5,
                    disable=(not progress or c != 0)
                )
            except ImportError:
                pass
        
        total_proposed = np.zeros(4)
        total_accepted = np.zeros(4)
        for i in seq:
            t, z, mu, extra, a, b = kernel.sweep(t, z, mu, extra, scales, rng)
            total_proposed += a
            total_accepted += b
            if i<self.burn_in:
                ct+=a;
                ac+=b
                if (i+1)%100==0:
                    # Adaptive scaling of MCMC jumps
                    # Looking to get to an optimum acceptance rate.
                    active=ct>0; scales[active] *= np.exp(.5*(ac[active]/ct[active]-.35))
                    scales=np.clip(scales, .015, 30.);
                    ct[:]=0;
                    ac[:]=0
            else:
                count+=a
                acc+=b
                if (i-self.burn_in)%self.thin==0:
                
                    T[j] = t;
                    Z[j] = z;
                    H[j] = mu, self.tau_floor+extra, kernel.logp(t,z,mu,extra);
                    j+=1
                    
                # Live progress information
                if progress and c == 0 and (i + 1) % 100 == 0:

                    rate = (
                        total_accepted.sum()
                        / max(total_proposed.sum(), 1)
                    )

                    phase = (
                        "Burn-in" if i < self.burn_in
                        else "Sampling"
                    )

                    seq.set_postfix(
                        phase=phase,
                        acceptance=f"{rate:.3f}",
                        stored=j,
                        refresh=False
                    )
                    
        return T, Z, H, np.divide(acc, count, out=np.full(4, np.nan), where=count>0)

    def run(self,progress=True):
        """
        Fit independent chains.
        Parallel progress reports completed chains.
        Start each independently and with different seeds
        """
        jobs=self.n_jobs
        
        if jobs == 1:

            results = [
                self._chain(c, progress)
                for c in range(self.chains)
            ]

        else:

            from joblib import Parallel, delayed

            results = Parallel(n_jobs=jobs)(
                delayed(self._chain)(c, progress)
                for c in range(self.chains)
            )
            
        T, Z, H, A=[np.stack(x) for x in zip(*results)]
        
        dated_age=np.empty_like(Z)
        for c in range(self.chains):
            for j in range(T.shape[1]):
                dated_age[c,j] = np.interp(Z[c,j], self.grid,T[c,j])
            
        self.posterior=dict(grid_age = T,
                            dated_depth=Z,
                            dated_age = dated_age,
                            mu=H[...,0],
                            tau = H[...,1],
                            log_posterior = H[...,2],
                            acceptance = A)
        return self

    def _require(self):
        if self.posterior is None:
            raise RuntimeError('Call model.run() first.')
        return self.posterior

    def hyperparameters(self):
        """Chain x draw arrays. 
        exp(-mu) is typical physical growth"""
        
        p=self._require();
        mu=p['mu'];
        tau=p['tau']
        
        return dict(mu=mu,
                    tau=tau,
                    age_gradient=np.exp(mu),
                    growth_rate=np.exp(-mu))

    def hyperparameter_summary(self):
        rows=[]
        for name,a in self.hyperparameters().items():
            rows.append([name, *_summary(a.ravel()), np.mean(a), np.std(a,ddof=1)])
        return pd.DataFrame(rows,columns=['parameter',
                                          'q025',
                                          'q16',
                                          'median',
                                          'q84',
                                          'q975',
                                          'mean',
                                          'sd']).set_index('parameter')

    def age_draws(self,depth=None,*,
                   max_draws=None,seed=123):
        """
            Evaluate complete posterior curves at 
            arbitrary depths inside the internal grid.
        """
        p=self._require();
        A=p['grid_age'].reshape(-1,len(self.grid))
        
        if max_draws is not None:
            if int(max_draws)<1: raise ValueError('max_draws must be positive.')
            if len(A)>max_draws: A=A[np.random.default_rng(seed).choice(len(A),int(max_draws),replace=False)]
            
        if depth is None:
            return A
            
        q=np.atleast_1d(np.asarray(depth,float))
        if q.ndim!=1 or not np.isfinite(q).all() or np.any((q<self.grid[0])|(q>self.grid[-1])):
            raise ValueError('Query depths must be finite and inside the internal grid.')
            
        k=np.clip(np.searchsorted(self.grid, q, side='right')-1, 0, len(self.grid)-2)
        
        f=(q-self.grid[k])/(self.grid[k+1]-self.grid[k])
        
        return A[:,k]*(1-f) + A[:,k+1]*f

    def _output_depth(self,n_plot):
    
        if int(n_plot)<2:
            raise ValueError('n_plot must be at least 2.')
            
        a,b=self.nominal[[0,-1]]
        
        return np.unique(np.r_[np.linspace(a, b, int(n_plot)),
                         self.grid[(self.grid>=a)&(self.grid<=b)],
                         self.nominal])

    def dataframe(self,n_plot=2000,
                 max_draws=4000,save_path=None):
                 
        z=self._output_depth(n_plot);
        q=_summary(self.age_draws(z, max_draws=max_draws))
        df=pd.DataFrame(dict(depth=z, age_low95=q[0], age_low68=q[1],
                        age_median=q[2], age_high68=q[3],
                        age_high95=q[4]))
        if save_path is not None:
            df.to_csv(save_path,index=False)
        return df

    def plot(self,n_plot=2000,max_draws=4000,n_draws=50,age_units='yr',depth_units='mm'):
        z=self._output_depth(n_plot);
        a=self.age_draws(z,max_draws=max_draws);
        q=_summary(a)
        
        fig,ax=plt.subplots(figsize=(6,7))
        if n_draws:
            ii=np.random.default_rng(124).choice(len(a),min(n_draws,len(a)),replace=False)
            ax.plot(a[ii].T,z,color='0.5',lw=.5,alpha=.12)
            
        ax.fill_betweenx(z, q[0], q[4], color='#5E81AC', alpha=.20, label='95% credible interval')
        ax.fill_betweenx(z, q[1], q[3], color='#5E81AC', alpha=.35, label='68% credible interval')
        ax.plot(q[2], z, color='#253A56', lw=1.8, label='Posterior median')
        ax.errorbar(self.age, self.depth,
                    xerr=2*np.vstack([self.age_error_plot, self.age_error_high]),
                    yerr=2*self.depth_error,
                    fmt='o',color='#B66A50',
                    ecolor='0.25',
                    capsize=2,
                    label='Dates (±2σ)')
        
        ax.invert_yaxis();
        ax.set(xlabel=f'Age ({age_units})', ylabel=f'Depth ({depth_units})')
        ax.spines[['top','right']].set_visible(False);
        ax.legend(frameon=False);
        fig.tight_layout()
        return fig,ax

    def plot_hyperparameters(self,age_units='yr',depth_units='mm'):
        import matplotlib.pyplot as plt
        h=self.hyperparameters(); fig,axes=plt.subplots(1,3,figsize=(12,3.5))
        specs=[('mu',norm(loc=self.log_ref,scale=self.mu_log_sd),'Mean log age-gradient (μ)'),
               ('tau',halfnorm(loc=self.tau_floor,scale=self.tau_prior),'Log-gradient SD (τ)'),
               ('growth_rate',lognorm(s=self.mu_log_sd,scale=np.exp(-self.log_ref)),f'Typical growth ({depth_units}/{age_units})')]
        for ax,(key,prior,label) in zip(axes,specs):
            a=h[key].ravel(); q=np.percentile(a,[2.5,50,97.5]); ax.hist(a,bins=40,density=True,color='#5E81AC',alpha=.65,label='Posterior')
            lo=min(a.min(),prior.ppf(.005)); hi=max(a.max(),prior.ppf(.995))
            if key=='growth_rate':
                # Log x-axis avoids hiding the posterior when the prior is broad.
                ax.clear(); bins=np.geomspace(lo,hi,65); ax.hist(a,bins=bins,density=True,color='#5E81AC',alpha=.65,label='Posterior'); ax.set_xscale('log'); x=np.geomspace(lo,hi,500)
            else: x=np.linspace(lo,hi,500)
            ax.plot(x,prior.pdf(x),'--',color='0.25',label='Prior'); ax.axvspan(q[0],q[2],color='#5E81AC',alpha=.12); ax.axvline(q[1],color='#253A56',lw=1.5,label='Median')
            ax.set(xlabel=label,ylabel='Density'); ax.spines[['top','right']].set_visible(False)
        axes[0].legend(frameon=False); fig.tight_layout(); return fig,axes

    def growth_draws(self,physical=True):
        """Chain x draw x grid interval. Physical=True returns depth/age."""
        gradient=np.diff(self._require()['grid_age'],axis=-1)/np.diff(self.grid)
        return 1/gradient if physical else gradient

    def plot_growth(self,age_units='yr',depth_units='mm',physical=True):
        import matplotlib.pyplot as plt
        a=self.growth_draws(physical).reshape(-1,len(self.grid)-1);
        q=_summary(a)
        
        # Piecewise-constant growth is the derivative of each sampled age-depth curve
        
        z=np.repeat(self.grid,2)[1:-1];
        q=np.repeat(q,2,axis=1)
        
        fig,ax=plt.subplots(figsize=(5,7));
        
        ax.fill_betweenx(z,q[0],q[4],color='#5E81AC',alpha=.2,label='95% credible interval');
        ax.fill_betweenx(z,q[1],q[3],color='#5E81AC',alpha=.35,label='68% credible interval')
        ax.plot(q[2],z,color='#253A56',label='Median')
        ax.set_ylim(self.nominal[-1],self.nominal[0]);
        ax.set(xlabel=f'Growth ({depth_units}/{age_units})' if physical else f'Age gradient ({age_units}/{depth_units})', ylabel=f'Depth ({depth_units})');
        
        ax.set_xscale('log');
        ax.spines[['top','right']].set_visible(False);
        ax.legend(frameon=False);
        fig.tight_layout();
        
        return fig,ax

    def plot_traces(self):
        import matplotlib.pyplot as plt
        p=self._require();
        fig,axes=plt.subplots(3,1,figsize=(10,6),sharex=True)
        
        for ax,key in zip(axes,['mu','tau','log_posterior']):
            for c,a in enumerate(p[key]):
                ax.plot(np.arange(len(a))*self.thin,a,lw=.65,alpha=.8,label=f'Chain {c+1}')
                
            ax.set_ylabel(key); ax.spines[['top','right']].set_visible(False)
            
        axes[0].legend(frameon=False, ncol=min(self.chains,4));
        axes[-1].set_xlabel('Post-warmup sweep');
        fig.tight_layout();
        
        return fig,axes

    def diagnostics(self):
        """
        Rank-normalized folded split R-hat, 
        for hyperparameters, ages and depths.
        """
        p=self._require(); a=np.concatenate([p['mu'][...,None],p['tau'][...,None],p['grid_age'],p['dated_depth']],axis=-1)
        names=['mu','tau']+[f'grid_age_{i}' for i in range(len(self.grid))]+[f'dated_depth_{i}' for i in range(len(self.nominal))]
        n=a.shape[1]//2
        if self.chains<2 or n<2: return pd.DataFrame({'parameter':names,'rhat':np.nan})
        y=np.concatenate([a[:,:n],a[:,-n:]],axis=0)
        
        def rhat(x):
            shape=x.shape;
            flat=x.reshape(-1, shape[-1]);
            ranks=rankdata(flat, axis=0);
            v=ndtri((ranks-.375)/(len(flat)+.25)).reshape(shape)
            W=v.var(axis=1, ddof=1).mean(axis=0);
            B=n*v.mean(axis=1).var(axis=0, ddof=1)
            
            return np.sqrt(np.divide((n-1)/n*W+B/n, W, out=np.full_like(W, np.nan), where=W>0))
            
        r=np.maximum(rhat(y),rhat(np.abs(y-np.median(y, axis=(0,1)))))
        return pd.DataFrame({'parameter':names,'rhat':r})

    def acceptance(self):
        return pd.DataFrame(self._require()['acceptance'],
                            columns=['grid','depth','block_global', 'tau'],
                            index=pd.Index(np.arange(1, self.chains+1), name='chain'))

    def save_posterior(self,path='IBIS_posterior.npz'):
        path=Path(path)
        if path.suffix!='.npz': path=path.with_suffix('.npz')
        np.savez_compressed(path,
                            grid=self.grid,
                            nominal_depth=self.nominal,
                            rate_ref=self.rate_ref,
                            mu_log_sd=self.mu_log_sd,
                            tau_prior=self.tau_prior,
                            tau_floor=self.tau_floor,
                            corr_depth=self.corr_depth,
                            thin=self.thin,
                            **self._require())
        return path
