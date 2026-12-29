"""Per-bit constant distribution translation for the existing fixed carrier."""
import torch
from sd21_original import method as original
from common import read_json

TRAIN_MICRO_BATCH = 2


class Teacher(original.Teacher):
    def __init__(self, source, adapter=None):
        super().__init__(source, adapter)
        calibration = read_json(source / 'teacher_fp/per_bit_calibration.json')
        self.displacements = torch.tensor(calibration['a'], device='cuda', dtype=torch.float32)
        if self.displacements.shape != self.carrier.signs.shape:
            raise RuntimeError('Per-bit displacement/carrier shape mismatch')

    def objective_parts(self, text, noisy, t):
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
        return P, W, {'P': float(P.detach()), 'W': float(W.detach()), **stats}, int(mask.sum())

    def objective(self, text, noisy, t):
        P, W, stats, _ = self.objective_parts(text, noisy, t)
        return P + W, stats

    def gradients(self, ids, noise, t, native, reference, backward):
        clean, text, noisy = self.prepare(ids, noise, t)
        batch = len(ids)
        active_total = int((t <= self.config['semantic_t_max']).sum())
        measured = {}
        for start in range(0, batch, TRAIN_MICRO_BATCH):
            stop = min(start + TRAIN_MICRO_BATCH, batch)
            P, W, stats, active = self.objective_parts(text[start:stop], noisy[start:stop], t[start:stop].cuda())
            p_weight = (stop - start) / batch
            w_weight = active / active_total if active_total else 0.
            backward(P * p_weight + W * w_weight)
            for name, value in stats.items():
                weight = p_weight if name == 'P' else w_weight
                measured[name] = measured.get(name, 0.) + value * weight
        measured['O'] = measured.get('P', 0.) + measured.get('W', 0.)
        if not native:
            return measured

        gq = [torch.zeros_like(p) for p in self.params]
        gm = [torch.zeros_like(p) for p in self.params]
        lp, scores, floors = [], [], []
        for Q, M, value, floor in self.native(ids, clean, text, reference):
            a = torch.autograd.grad(Q.sum() / batch, self.params, retain_graph=True, allow_unused=True)
            b = torch.autograd.grad(M.sum() / batch, self.params, allow_unused=True)
            with torch.no_grad():
                for total_q, total_m, x, y in zip(gq, gm, original.dense(a, self.params),
                                                  original.dense(b, self.params)):
                    total_q.add_(x); total_m.add_(y)
            lp += Q.tolist(); scores += value.tolist(); floors += floor.tolist()
        base, (nq, nm) = original.add_equal_norm(self.params, [gq, gm])
        mean = lambda values: sum(values) / len(values)
        measured.update(lpips=mean(lp), score=mean(scores), floor=mean(floors), norm_O=base,
                        norm_Q=nq, norm_M=nm,
                        below_floor=sum(score < floor for score, floor in zip(scores, floors)))
        return measured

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
