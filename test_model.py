import sys
sys.path.insert(0, '/Volumes/Work/CULL&EDIT')

from tests.synth import synth_style_samples
import numpy as np
from app.training.regressor_numpy import HeteroscedasticRidge

samples = synth_style_samples(12, 22)
target_names = ['temp_delta', 'tint_delta', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'texture', 'clarity', 'dehaze', 'vibrance', 'saturation', 'param_shadows', 'param_darks', 'param_lights', 'param_highlights', 'shadow_tint', 'red_hue', 'red_sat', 'green_hue', 'green_sat', 'blue_hue', 'blue_sat', 'hsl_hue_red', 'hsl_hue_orange', 'hsl_hue_yellow', 'hsl_hue_green', 'hsl_hue_aqua', 'hsl_hue_blue', 'hsl_hue_purple', 'hsl_hue_magenta', 'hsl_sat_red', 'hsl_sat_orange', 'hsl_sat_yellow', 'hsl_sat_green', 'hsl_sat_blue', 'hsl_sat_purple', 'hsl_sat_magenta', 'hsl_lum_red', 'hsl_lum_orange', 'hsl_lum_yellow', 'hsl_lum_green', 'hsl_lum_aqua', 'hsl_lum_blue', 'hsl_lum_purple', 'hsl_lum_magenta', 'split_shadow_hue', 'split_shadow_sat', 'split_highlight_hue', 'split_highlight_sat', 'split_balance']

samples = synth_style_samples(12, 22)
X = np.stack([s.features for s in samples])
target_names = ['temp_delta', 'tint_delta', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'texture', 'clarity', 'dehaze', 'vibrance', 'saturation', 'param_shadows', 'param_darks', 'param_lights', 'param_highlights', 'shadow_tint', 'red_hue', 'red_sat', 'green_hue', 'green_sat', 'blue_hue', 'blue_sat', 'hsl_hue_red', 'hsl_hue_orange', 'hsl_hue_yellow', 'hsl_hue_green', 'hsl_hue_aqua', 'hsl_hue_blue', 'hsl_hue_purple', 'hsl_hue_magenta', 'hsl_sat_red', 'hsl_sat_orange', 'hsl_sat_yellow', 'hsl_sat_green', 'hsl_sat_blue', 'hsl_sat_purple', 'hsl_sat_magenta', 'hsl_lum_red', 'hsl_lum_orange', 'hsl_lum_yellow', 'hsl_lum_green', 'hsl_lum_aqua', 'hsl_lum_blue', 'hsl_lum_purple', 'hsl_lum_magenta', 'hsl_sat_red', 'hsl_sat_orange', 'hsl_sat_yellow', 'hsl_sat_green', 'hsl_sat_blue', 'hsl_sat_purple', 'hsl_sat_magenta', 'hsl_lum_red', 'hsl_lum_orange', 'hsl_lum_yellow', 'hsl_lum_green', 'hsl_lum_aqua', 'hsl_lum_blue', 'hsl_lum_purple', 'hsl_lum_magenta', 'split_shadow_hue', 'split_shadow_sat', 'split_highlight_hue', 'split_highlight_sat', 'split_balance']

samples = synth_style_samples(12, 22)
X = np.stack([s.features for s in samples])
target_names = ['temp_delta', 'tint_delta', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'texture', 'clarity', 'dehaze', 'vibrance', 'saturation', 'param_shadows', 'param_darks', 'param_lights', 'param_highlights', 'shadow_tint', 'red_hue', 'red_sat', 'green_hue', 'green_sat', 'blue_hue', 'blue_sat', 'hsl_hue_red', 'hsl_hue_orange', 'hsl_hue_yellow', 'hsl_hue_green', 'hsl_hue_aqua', 'hsl_hue_blue', 'hsl_hue_purple', 'hsl_hue_magenta', 'hsl_sat_red', 'hsl_sat_orange', 'hsl_sat_yellow', 'hsl_sat_green', 'hsl_sat_blue', 'hsl_sat_purple', 'hsl_sat_magenta', 'hsl_lum_red', 'hsl_lum_orange', 'hsl_lum_yellow', 'hsl_lum_green', 'hsl_lum_aqua', 'hsl_lum_blue', 'hsl_lum_purple', 'hsl_lum_magenta', 'hsl_sat_red', 'hsl_sat_orange', 'hsl_sat_yellow', 'hsl_sat_green', 'hsl_sat_blue', 'hsl_sat_purple', 'hsl_sat_magenta', 'hsl_lum_red', 'hsl_lum_orange', 'hsl_lum_yellow', 'hsl_lum_green', 'hsl_lum_aqua', 'hsl_lum_blue', 'hsl_lum_purple', 'hsl_lum_magenta', 'split_shadow_hue', 'split_shadow_sat', 'split_highlight_hue', 'split_highlight_sat', 'split_balance']

samples = synth_style_samples(12, 22)
X = np.stack([s.features for s in samples])
Y = np.stack([[s.values.get(n, 0.0) for n in target_names] for s in samples])

print('X shape:', X.shape)
print('Y shape:', Y.shape)

from app.training.regressor_numpy import HeteroscedasticRidge
model = HeteroscedasticRidge(l2=5.0).fit(X, Y)
print('W shape:', model.W.shape)
print('W max:', model.W.max(), 'W min:', model.W.min(), 'W mean:', model.W.mean())
print('Any non-zero:', (model.W != 0).any())