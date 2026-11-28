import copy
import json
from pathlib import Path
import unittest
import numpy as np
from data_generation.transforms import sensor_view,feature_payload
from data_generation.validation import validate_config

def public_contract_fixture():
    """Synthetic schema fixture only; never a substitute for frozen B05 data."""
    config = {'schema_version': 'B05Collection/1.0', 'physical_health_label_available': False,
              'visual_stride_steps': 1, 'visual_window_steps': 2, 'profiles': {}, 'episodes': []}
    for environment, size, index in [('AtropineEnvGym', 39, 6), ('MAbEnvGym', 1970, 17)]:
        config['profiles'][environment] = {'sensor_index': index, 'observation_size': size,
                                          'feature_indices': [index]}
        for number, (split, fault) in enumerate([
            ('train', None), ('validation', None), ('test', None),
            ('validation', {'kind': 'bias', 'first_step': 1, 'last_step': 2, 'multiplier': 1.1}),
            ('test', {'kind': 'noise', 'first_step': 1, 'last_step': 2, 'sigma': .1}),
            ('test', {'kind': 'missing', 'first_step': 1, 'last_step': 2}),
        ]):
            config['episodes'].append({'episode_id': f'public-fixture-{environment}-{number}',
                'environment_id': environment, 'seed': number, 'split': split,
                'horizon_steps': 2, 'initial_buffer_offset_dm': 0., 'fault': fault})
    return config

class B05TransformTests(unittest.TestCase):
    def test_injection_does_not_mutate_true_state_and_has_independent_rng(self):
        original=[10.,20.];fault={'kind':'bias','first_step':2,'last_step':3,'multiplier':1.2}
        view,mask,label,event=sensor_view(original,index=1,step=2,fault=fault,rng=np.random.default_rng(1))
        self.assertEqual(original,[10.,20.]);self.assertEqual(view,[10.,24.]);self.assertEqual(label['sensor_fault_label'],1);self.assertIsNone(label['physical_health_label'])
        quiet=sensor_view(original,index=1,step=1,fault=fault,rng=np.random.default_rng(1));self.assertEqual(quiet[2]['sensor_fault_label'],0)
    def test_missing_is_null_with_explicit_mask_not_zero(self):
        fault={'kind':'missing','first_step':1,'last_step':2}
        view,mask,label,event=sensor_view([12.],index=0,step=1,fault=fault,rng=np.random.default_rng(2))
        self.assertEqual(view,[None]);self.assertEqual(mask,[True]);self.assertEqual(feature_payload(view,mask,indices=[0],scale=1,unit='dimensionless')['text'],'measurement unavailable')
    def test_noise_replays_from_seed(self):
        fault={'kind':'noise','first_step':1,'last_step':2,'sigma':.2}
        a=sensor_view([12.],index=0,step=1,fault=fault,rng=np.random.default_rng(4))
        b=sensor_view([12.],index=0,step=1,fault=fault,rng=np.random.default_rng(4))
        self.assertEqual(a,b)
    def test_features_have_no_label_episode_seed_or_split_fields(self):
        features=feature_payload([13.,14.],[False,False],indices=[1],scale=1,unit='dimensionless')
        self.assertEqual(features['series'],[14.]);self.assertNotIn('fault',features['text']);self.assertNotIn('episode_id',features)
    def test_bad_config_cannot_contaminate_training_or_duplicate_lineage_seed(self):
        config=public_contract_fixture()
        self.assertTrue(validate_config(config))
        for mode in ['fault_train','duplicate']:
            bad=copy.deepcopy(config)
            if mode=='fault_train':bad['episodes'][0]['fault']={'kind':'missing','first_step':1,'last_step':2}
            else:bad['episodes'].append(copy.deepcopy(bad['episodes'][0]))
            with self.assertRaises(ValueError):validate_config(bad)

    def test_primary_mab_fault_coverage_cannot_be_replaced_by_auxiliary_data(self):
        config=public_contract_fixture()
        config['episodes']=[row for row in config['episodes'] if row['environment_id']!='MAbEnvGym' or row['fault'] is None]
        with self.assertRaises(ValueError):validate_config(config)
