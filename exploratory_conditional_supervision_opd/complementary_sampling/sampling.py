import itertools
import numpy as np

ARMS = ('I', 'S', 'C-Random', 'C-Similar')


def group_positions(ids, weights, seed, similar):
    n = len(ids)
    rng = np.random.default_rng([seed, 1])
    if not similar:
        order = rng.permutation(n)
        return order[:n//4*4].reshape(-1,4), order[n//4*4:], 0
    keys = [ids[:,0], ids[:,1], ids[:,2], weights[:,0], *ids[:,3:].T, np.arange(n)]
    order = np.lexsort(tuple(reversed(keys)))
    pairs = ids[order,:2]
    start = np.flatnonzero(np.r_[True, np.any(pairs[1:] != pairs[:-1], axis=1)])
    size = np.diff(np.r_[start,n])
    take = np.arange(n)-np.repeat(start,size) < np.repeat(size//4*4,size)
    rest = rng.permutation(order[~take])
    cut = len(rest)//4*4
    return np.r_[order[take],rest[:cut]].reshape(-1,4),rest[cut:],len(rest)


def permutations(rng, n):
    return rng.permuted(np.broadcast_to(np.arange(16,dtype=np.int16),(n,16)),axis=1)


def mask_ranks(n, groups, tail, arm, seed):
    # Separate selection from group membership. Pair complementary rules on the same rank permutations.
    rng = np.random.default_rng([seed, 2])
    mask = np.zeros((n,16),dtype=bool)
    if arm == 'I':
        mask[np.arange(n)[:,None],permutations(rng,n)[:,:4]] = True
    else:
        perms = permutations(rng,len(groups))
        ranks = perms[:,:4][:,None,:] if arm=='S' else perms.reshape(-1,4,4)
        mask[groups[:,:,None],ranks] = True
        mask[tail[:,None],permutations(np.random.default_rng([seed,3]),len(tail))[:,:4]] = True
        if arm=='S':
            assert np.all(mask[groups] == mask[groups[:,0:1]])
        else:
            assert np.all(mask[groups].sum(axis=1)==1)
    assert np.all(mask.sum(axis=1)==4)
    return mask


def group_stats(groups, ids, w, trajectory):
    matches, distance, same = [], [], []
    for left,right in itertools.combinations(range(4),2):
        a,b = groups[:,left],groups[:,right]
        matches.append(np.mean(ids[a]==ids[b],axis=0))
        distance.append(np.abs(w[a]-w[b]).sum(1).mean())
        same.append(np.mean(trajectory[a]==trajectory[b]))
    return dict(rank_match=np.mean(matches,axis=0).tolist(), conditional_l1=float(np.mean(distance)),
                same_trajectory_pair=float(np.mean(same)),
                all_one_trajectory=float(np.mean(np.all(trajectory[groups]==trajectory[groups[:,:1]],axis=1))))
