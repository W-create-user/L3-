"""Shared CLI/Web simulation configuration; model bounds are not hazard limits."""
import math

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.agents.process_rules import ProcessRuleEngine
from l3_system.execution.controllers import BufferLevelPID
from l3_system.planning.goals import validate_goal_spec, validate_registry


def build_monitor(adapter, *, rules_path=None, allow_experimental=False):
    metadata = getattr(adapter, 'metadata', {})
    environment = metadata.get('environment_id')
    names = {'AtropineEnvGym': 'Atropine', 'MAbEnvGym': 'mAb'}
    rules = None
    if rules_path is not None:
        rules = ProcessRuleEngine.from_json(rules_path, allow_experimental=allow_experimental)
        if rules.environment != names.get(environment):
            raise ValueError('Process rules belong to a different environment')
        for variable in rules._config['variables'].values():
            if variable['coordinate'] != metadata.get(variable['source'] + '_coordinate'):
                raise ValueError('Process rule coordinates do not match the live adapter')
        if any(r['kind'] in {'freshness', 'rate'} for r in rules._rules):
            raise ValueError('Rate/freshness rules need a dedicated trusted timing provider')
    elif environment == 'MAbEnvGym':
        # Source-derived D24 buffer envelope, now available in the public entrypoint.
        rules = ProcessRuleEngine({
            'schema_version': 'ProcessRules/1.0', 'enabled': True, 'environment': 'mAb',
            'version': 'mab-live-buffer-envelope-20261128',
            'observation_shape': list(adapter.observation_space.shape),
            'action_shape': list(adapter.action_space.shape),
            'variables': {'h_model': {'source': 'observation', 'index': 17,
                'unit': 'dm / xscale[17]', 'coordinate': 'physical_divided_by_xscale'}},
            'rules': [{'rule_id': 'R-03-MAB-MODEL-BUFFER', 'kind': 'range',
                'enabled': True, 'priority': 1, 'variable': 'h_model',
                'lower': float(adapter.observation_space.low[17]),
                'upper': float(adapter.observation_space.high[17]),
                'basis': {'kind': 'model_definition',
                    'reference': 'vendor/smpl/smpl/envs/mabenv.py live observation Box; D24 definitions',
                    'reviewed_by': 'repository model-bound audit; not physical certification',
                    'reviewed_on': '2026-11-28'},
                'suggestion': 'Stop simulation advancement and inspect the pre-clip model state'}]})
    def context(*_):
        return {'environment': rules.environment,
                'episode_id': adapter.metadata.get('episode_id'),
                'variables': {name: {key: value[key] for key in ('unit', 'coordinate')}
                              for name, value in rules._config['variables'].items()}}
    return MonitoringAgent(adapter.action_space, adapter.observation_space,
                           process_rules=rules,
                           process_context_provider=context if rules and rules.enabled else None)


def build_goal_policy(adapter, goal, registry, controller='reference'):
    if controller not in {'reference', 'buffer-p'}:
        raise ValueError('Unknown controller')
    if controller == 'reference':
        return None
    registry = validate_registry(registry)
    goal = validate_goal_spec(goal, registry)
    variable = registry['variables'][goal['variable']]
    if (adapter.metadata.get('environment_id') != 'MAbEnvGym'
            or goal['environment_id'] != 'MAbEnvGym'
            or variable['source'] != 'observation' or variable['index'] != 17
            or variable['unit'] != 'dm' or variable['coordinate'] != 'physical_projection'):
        raise ValueError('buffer-p only controls mAb buffer height at index 17 in physical dm')
    # Existing D24 P baseline, not a trained/optimal controller. Source D_bf=5 dm;
    # dh/dt=(F_in-F_out)/Ac, dt=60 min. Rebuild setpoint after each goal revision.
    dt = adapter.metadata['sampling_period']
    if dt['unit'] != 'min' or dt['value'] != 60:
        raise ValueError('buffer-p requires the verified 60-minute mAb model')
    return BufferLevelPID(adapter, {
        'setpoint_dm': (goal['target_range']['lower'] + goal['target_range']['upper']) / 2,
        'kp_L_min_per_dm': math.pi * (5 / 2) ** 2 / 60,
        'ki_L_min_per_dm_min': 0., 'kd_L_min_min_per_dm': 0., 'sampling_period_min': 60.})
