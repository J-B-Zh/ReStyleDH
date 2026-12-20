import copy
import math


def validate_dense_graph_change(previous,current):
    changed={'graph_node_size','graph_layout'}
    if previous.get('graph_node_size')!=256 or previous.get('graph_layout')!='tiles256_v2':
        raise ValueError('Dense CGI migration requires the previous 256-pixel node layout')
    if current.get('graph_node_size')!=32 or current.get('graph_layout')!='feature_grid_v1':
        raise ValueError('Dense CGI target must use individual feature cells')
    if {k:v for k,v in previous.items() if k not in changed}!={k:v for k,v in current.items() if k not in changed}:
        raise ValueError('Only CGI node granularity may change during this migration')


def migrate_dense_graph(state,current_config,checkpoint):
    validate_dense_graph_change(state['generator_config'],current_config)
    migrated=dict(state,generator_config=current_config)
    info=dict(state.get('initialization_info') or {})
    info['architecture_changes']=list(info.get('architecture_changes',[]))+[dict(
        action='CGI_without_feature_pooling',source=checkpoint,step=state['global_step'],
        previous=state['generator_config'],current=current_config,
        nodes_for_1024_input=[16,1024],query_chunk_size=128,
        preserved=['all G/D parameters and buffers','KD heads','optimizers','schedulers','epoch/cursor','per-rank RNG','style centers'])]
    migrated['initialization_info']=info
    return migrated


def migrate_cgi_policy(state, current_config, checkpoint):
    previous = state['generator_config']
    changed = {'graph_context_candidates', 'graph_neighbor_ratio'}
    if (previous.get('graph_context_candidates', 'intact') != 'intact'
            or previous.get('graph_neighbor_ratio') is not None):
        raise ValueError('CGI policy migration requires the previous intact/fixed policy')
    ratio = current_config.get('graph_neighbor_ratio')
    if (current_config.get('graph_context_candidates') != 'all'
            or isinstance(ratio, bool) or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio) or not 0 < ratio <= 1):
        raise ValueError('CGI policy target must use all nodes and a finite ratio in (0, 1]')
    if ({k: v for k, v in previous.items() if k not in changed}
            != {k: v for k, v in current_config.items() if k not in changed}):
        raise ValueError('Only CGI candidate and neighbour policies may change during this migration')
    current = copy.deepcopy(current_config)
    info = copy.deepcopy(state.get('initialization_info') or {})
    info['architecture_changes'] = list(info.get('architecture_changes', [])) + [dict(
        action='CGI_all_nodes_ratio', source=str(checkpoint), step=state['global_step'],
        previous=copy.deepcopy(previous), current=current, includes_self=True,
        preserved=['all G/D parameters and buffers', 'KD heads', 'optimizers', 'schedulers',
                   'epoch/cursor', 'per-rank RNG', 'style centers', 'KD warmup', 'loss settings'])]
    return dict(state, generator_config=current, initialization_info=info)


def migrate_spatial_cgi(state, current_config, checkpoint):
    previous = state['generator_config']
    changed = {'graph_node_size', 'graph_layout', 'graph_node_representation'}
    if (previous.get('graph_node_size') != 32 or previous.get('graph_layout') != 'feature_grid_v1'
            or previous.get('graph_node_representation', 'vector') != 'vector'):
        raise ValueError('Spatial CGI migration requires the previous dense feature-cell graph')
    if (current_config.get('graph_node_size') != 256
            or current_config.get('graph_layout') != 'tiles256_spatial_v1'
            or current_config.get('graph_node_representation') != 'spatial_patch'):
        raise ValueError('Spatial CGI target must retain 256-image-block spatial patches')
    if ({k: v for k, v in previous.items() if k not in changed}
            != {k: v for k, v in current_config.items() if k not in changed}):
        raise ValueError('Only CGI node representation/layout may change during this migration')
    current = copy.deepcopy(current_config)
    info = copy.deepcopy(state.get('initialization_info') or {})
    info['architecture_changes'] = list(info.get('architecture_changes', [])) + [dict(
        action='CGI_spatial_image_blocks', source=str(checkpoint), step=state['global_step'],
        previous=copy.deepcopy(previous), current=current, nodes_for_1024_input=[1024, 16],
        node_shape_for_1024=[768, 8, 8], similarity='cosine over flattened Cx8x8',
        aggregation='existing channel affine applied independently at all 8x8 locations',
        preserved=['all G/D parameters and buffers', 'KD heads', 'optimizers', 'schedulers',
                   'epoch/cursor', 'per-rank RNG', 'style centers', 'KD warmup', 'loss settings'])]
    return dict(state, generator_config=current, initialization_info=info)
