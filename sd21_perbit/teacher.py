"""Per-bit constant distribution translation for the existing fixed carrier."""
import torch
from sd21_original import method as original
from common import read_json


class Teacher(original.Teacher):
    def __init__(self, source, adapter=None):
        super().__init__(source, adapter)
        calibration = read_json(source / 'teacher_fp/per_bit_calibration.json')
        self.displacements = torch.tensor(calibration['a'], device='cuda', dtype=torch.float32)
        if self.displacements.shape != self.carrier.signs.shape:
            raise RuntimeError('Per-bit displacement/carrier shape mismatch')

    def objective(self, text, noisy, t):
        from semantic_teacher_train import predicted_x0
        from semantic_threshold import cfg_prediction
        ext = self.ext
        empty = ext.text([''] * len(noisy))
        with torch.no_grad():
            clean_c = ext.unet(noisy, t, encoder_hidden_states=text).sample
            clean_u = ext.unet(noisy, t, encoder_hidden_states=empty).sample
        with torch.autocast('cuda', dtype=torch.bfloat16):
            fp_c = self.unet(noisy, t, encoder_hidden_states=text).sample
            fp_u = self.unet(noisy, t, encoder_hidden_states=empty).sample
        P = (.5 * (fp_c.float() - clean_c.float()).square().mean()
             + .5 * (fp_u.float() - clean_u.float()).square().mean())
        paths, stats = [], {}
        mask = t <= self.config['semantic_t_max']
        if mask.any():
            nz, tt, tx = noisy[mask], t[mask], text[mask]
            with torch.no_grad():
                z0 = predicted_x0(self.scheduler, nz, cfg_prediction(clean_c, clean_u)[mask], tt)
            z = predicted_x0(self.scheduler, nz, cfg_prediction(fp_c, fp_u)[mask], tt)
            desired = self.displacements * self.carrier.signs
            for name, path in (('latent', lambda v: v), ('cycle', ext.cycle)):
                with torch.no_grad():
                    q0 = self.carrier.coordinates(ext.encode_latent(path(z0), text_hidden=tx))
                q = self.carrier.coordinates(ext.encode_latent(path(z), text_hidden=tx))
                value = (q - q0 - desired[None, :]).square().mean()
                paths.append(value)
                stats[f'W_{name}'] = float(value.detach())
                stats[f'shift_{name}'] = float(((q.detach() - q0) * self.carrier.signs).mean())
        W = torch.stack(paths).mean() if paths else P.new_zeros(())
        return P + W, {'P': float(P.detach()), 'W': float(W.detach()), **stats}

    def native(self, ids, clean, text, reference):
        from diffusers import PNDMScheduler
        from semantic_teacher import pixels
        for start in range(0, len(ids), original.NATIVE_MICRO):
            picked = ids[start:start + original.NATIVE_MICRO]
            sl = slice(start, start + len(picked))
            seeds = [self.config['seed'] * 1000000 + self.rows[i]['image_id'] for i in picked]
            noise = torch.cat([torch.randn((1, 4, 64, 64),
                generator=torch.Generator('cuda').manual_seed(s), device='cuda', dtype=torch.float16) for s in seeds])
            hidden = self.ext.text([''] * len(picked) + [self.rows[i]['text'] for i in picked]).half()
            scheduler = PNDMScheduler.from_pretrained(self.assets['teacher_clean'], subfolder='scheduler',
                                                       local_files_only=True)
            x = original.rgb8(original.decode(self.ext.vae, original.sample_tail(
                self.unet, scheduler, noise, hidden, self.config['inference_steps'])).float())

            def signed_coordinates(rgb):
                features = self.ext.encode_latent(self.ext.image_latent(rgb), text_hidden=text[sl])
                return self.carrier.coordinates(features) * self.carrier.signs

            with torch.no_grad():
                reference_r = signed_coordinates(pixels([reference / original.image_name(i) for i in picked]))
            value_r = signed_coordinates(x)
            Q = self.lpips(x, clean[sl]).reshape(len(picked), -1).mean(1)
            # M is the per-image, per-bit one-sided preservation loss from the specification.
            M = (reference_r - value_r).clamp_min(0).square().mean(-1)
            yield Q, M, value_r.mean(-1), reference_r.mean(-1)
