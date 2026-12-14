# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss


@register_loss("unimol")
class UniMolLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.padding_idx = task.dictionary.pad()
        self.seed = task.seed
        self.dist_mean = 6.312581655060595
        self.dist_std = 3.3899264663911888

    def forward(self, model, sample, reduce=True):
        input_key = "net_input"
        target_key = "target"
        masked_tokens = sample[target_key]["tokens_target"].ne(self.padding_idx)
        sample_size = masked_tokens.long().sum()
        (
            logits_encoder, # masked atom-type prediction [batch_size,seq_len,atom_type_num]
            encoder_distance, # inter-atomic distance prediction
            encoder_coord, # atom coordinate prediction
            x_norm,
            delta_encoder_pair_rep_norm,
            attention_probs
        ) = model(**sample[input_key], encoder_masked_tokens=masked_tokens)
        target = sample[target_key]["tokens_target"]
        if masked_tokens is not None:
            target = target[masked_tokens]
        masked_token_loss = F.nll_loss(
            F.log_softmax(logits_encoder, dim=-1, dtype=torch.float32),
            target, # target holds the masked positions, [padding_idx,padding_idx,mask_atom_num1,mask_atom_num2,...]
            ignore_index=self.padding_idx, # ignore padding_idx positions, only compute loss at masked positions
            reduction="mean",
        )
        masked_pred = logits_encoder.argmax(dim=-1)
        masked_hit = (masked_pred == target).long().sum()
        masked_cnt = sample_size
        loss = masked_token_loss * self.args.masked_token_loss
        logging_output = {
            "sample_size": 1,
            "bsz": sample[target_key]["tokens_target"].size(0),
            "seq_len": sample[target_key]["tokens_target"].size(1)
            * sample[target_key]["tokens_target"].size(0),
            "masked_token_loss": masked_token_loss.data,
            "masked_token_hit": masked_hit.data,
            "masked_token_cnt": masked_cnt,
        }

        if encoder_coord is not None:
            # real = mask + delta
            coord_target = sample[target_key]["coord_target"] 
            masked_coord_loss = F.smooth_l1_loss(
                encoder_coord[masked_tokens].view(-1, 3).float(), # only take masked atoms
                coord_target[masked_tokens].view(-1, 3),
                reduction="mean",
                beta=1.0,
            )
            loss = loss + masked_coord_loss * self.args.masked_coord_loss
            # restore the scale of loss for displaying
            logging_output["masked_coord_loss"] = masked_coord_loss.data

        if encoder_distance is not None:
            dist_masked_tokens = masked_tokens
            masked_dist_loss = self.cal_dist_loss(
                sample, encoder_distance, dist_masked_tokens, target_key, normalize=True
            )
            loss = loss + masked_dist_loss * self.args.masked_dist_loss
            logging_output["masked_dist_loss"] = masked_dist_loss.data

        if self.args.x_norm_loss > 0 and x_norm is not None:
            loss = loss + self.args.x_norm_loss * x_norm
            logging_output["x_norm_loss"] = x_norm.data

        if (
            self.args.delta_pair_repr_norm_loss > 0
            and delta_encoder_pair_rep_norm is not None
        ):
            loss = (
                loss + self.args.delta_pair_repr_norm_loss * delta_encoder_pair_rep_norm
            )
            logging_output[
                "delta_pair_repr_norm_loss"
            ] = delta_encoder_pair_rep_norm.data

        logging_output["loss"] = loss.data
        return loss, 1, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        bsz = sum(log.get("bsz", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        seq_len = sum(log.get("seq_len", 0) for log in logging_outputs)
        metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
        metrics.log_scalar("seq_len", seq_len / bsz, 1, round=3)

        masked_loss = sum(log.get("masked_token_loss", 0) for log in logging_outputs)
        metrics.log_scalar(
            "masked_token_loss", masked_loss / sample_size, sample_size, round=3
        )

        masked_acc = sum(
            log.get("masked_token_hit", 0) for log in logging_outputs
        ) / sum(log.get("masked_token_cnt", 0) for log in logging_outputs)
        metrics.log_scalar("masked_acc", masked_acc, sample_size, round=3)

        masked_coord_loss = sum(
            log.get("masked_coord_loss", 0) for log in logging_outputs
        )
        if masked_coord_loss > 0:
            metrics.log_scalar(
                "masked_coord_loss",
                masked_coord_loss / sample_size,
                sample_size,
                round=3,
            )

        masked_dist_loss = sum(
            log.get("masked_dist_loss", 0) for log in logging_outputs
        )
        if masked_dist_loss > 0:
            metrics.log_scalar(
                "masked_dist_loss", masked_dist_loss / sample_size, sample_size, round=3
            )

        x_norm_loss = sum(log.get("x_norm_loss", 0) for log in logging_outputs)
        if x_norm_loss > 0:
            metrics.log_scalar(
                "x_norm_loss", x_norm_loss / sample_size, sample_size, round=3
            )

        delta_pair_repr_norm_loss = sum(
            log.get("delta_pair_repr_norm_loss", 0) for log in logging_outputs
        )
        if delta_pair_repr_norm_loss > 0:
            metrics.log_scalar(
                "delta_pair_repr_norm_loss",
                delta_pair_repr_norm_loss / sample_size,
                sample_size,
                round=3,
            )

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return True

    def cal_dist_loss(self, sample, dist, masked_tokens, target_key, normalize=False):
        dist_masked_tokens = masked_tokens
        masked_distance = dist[dist_masked_tokens, :]
        # dist has shape [batch_size, max_len, max_len], masked_tokens has shape [batch_size, max_len], so masked_distance has shape [batch_size, max_len, 1]
        # masked_distance is the distance from each masked atom to all atoms
        masked_distance_target = sample[target_key]["distance_target"][
            dist_masked_tokens
        ]
        # padding distance
        nb_masked_tokens = dist_masked_tokens.sum(dim=-1)
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.padding_idx) # ignore distances between atoms and pad tokens
        masked_src_tokens_expanded = torch.repeat_interleave(masked_src_tokens, nb_masked_tokens, dim=0)
        #
        if normalize:
            masked_distance_target = (
                masked_distance_target.float() - self.dist_mean
            ) / self.dist_std
        masked_dist_loss = F.smooth_l1_loss(
            masked_distance[masked_src_tokens_expanded].view(-1).float(),
            masked_distance_target[masked_src_tokens_expanded].view(-1),
            reduction="mean",
            beta=1.0,
        )
        return masked_dist_loss


@register_loss("unimol_infer")
class UniMolInferLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.padding_idx = task.dictionary.pad()
        self.bos_idx = task.dictionary.bos()
        self.eos_idx = task.dictionary.eos()

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        input_key = "net_input"
        target_key = "target"
        src_tokens = sample[input_key]["src_tokens"]
        token_mask = (src_tokens.ne(self.padding_idx) & src_tokens.ne(self.bos_idx) & src_tokens.ne(self.eos_idx))
        # token_mask_bos  = (src_tokens.ne(self.padding_idx))
        (
            encoder_rep, #[batch_size, seq_len, embed_dim]
            encoder_pair_rep,
            attention_output,
        ) = model(**sample[input_key], features_only=True)
        sample_size = sample[input_key]["src_tokens"].size(0) # the batch size
        encoder_rep_list = []
        encoder_pair_rep_list = []
        attention_output_list = []
        if 'pdb_id' in sample[target_key].keys():
            name_key = 'pdb_id'
        elif 'smi_name' in sample[target_key].keys():
            name_key = 'smi_name'
        else:
            raise NotImplementedError("No name key in the original data")
        
        # [batch_size, num_heads, seq_len, seq_len]
        # for each sample in the batch there are num_heads attention heads; each head yields a seq_len x seq_len attention matrix (weight/correlation from query positions to key positions)
        attention_output_mean = attention_output.mean(dim=1)  # average over heads for each sample
        # print("attention_output_mean shape: ", attention_output_mean.shape) # [batch_size, seq_len, seq_len] 

        for i in range(sample_size):  # rm padding bos eos token
            encoder_rep_list.append(encoder_rep[i][token_mask[i]].data.cpu().numpy())
            # attention_output_list.append(attention_output[i][token_mask_bos[i],:][:, token_mask_bos[i]][0].data.cpu().numpy()) # keeps the bos and eos positions
            attention_output_list.append(attention_output_mean[i][token_mask[i],:][:, token_mask[i]][0].data.cpu().numpy()) # only real tokens, with bos, eos and padding removed
            # take row 0, i.e. the importance of other tokens to bos
            encoder_pair_rep_list.append(encoder_pair_rep[i][token_mask[i], :][:, token_mask[i]].data.cpu().numpy())
        logging_output = {
                "mol_repr_cls": encoder_rep[:, 0, :].data.cpu().numpy(),  # get cls token
                "atom_repr": encoder_rep_list,
                "pair_repr": encoder_pair_rep_list,
                "data_name": sample[target_key][name_key],
                "bsz": sample[input_key]["src_tokens"].size(0),
                "attention_output": attention_output_list,
            }
        return 0, sample_size, logging_output


@register_loss("unimol_infer_VS_reg")
class UniMolInferVSRegLoss(UnicoreLoss):
    """VS regression inference loss: skips loss computation entirely.
    Applies mean/std denormalization if the task has them set.
    Returns 'predict' (raw regression value) instead of 'prob'.
    """
    def __init__(self, task):
        super().__init__(task)
        self.padding_idx = task.dictionary.pad()
        self.bos_idx = task.dictionary.bos()
        self.eos_idx = task.dictionary.eos()

    def forward(self, model, sample, reduce=True):
        net_output = model(
            **sample["net_input"],
            features_only=True,
            classification_head_name=self.args.classification_head_name,
        )
        reg_output = net_output[0]

        attention_output_list = []
        attention_output = net_output[-1]
        input_key = "net_input"
        src_tokens = sample[input_key]["src_tokens"]
        # Column mask: real atom tokens only (drop padding / bos / eos). COLUMNS only --
        # the query row is [CLS], located separately below.
        atom_mask = (src_tokens.ne(self.padding_idx) & src_tokens.ne(self.bos_idx) & src_tokens.ne(self.eos_idx))

        sample_size = src_tokens.size(0)

        attention_output_mean = attention_output.mean(dim=1)
        # Take the [CLS] (= bos) attention row. The molecule-level representation is read out
        # from encoder_rep[:, 0] ([CLS]) and fed to the FFN head, so the [CLS] row is by
        # definition "which atoms the model attends to when forming its prediction".
        #
        # NOTE (bug fixed here): the previous code masked rows AND columns with a mask that
        # already excludes bos, then took [0] -- which was therefore the FIRST HEAVY ATOM's
        # row, a chemically arbitrary reference fixed by SMILES atom ordering, not [CLS].
        # Measured on 1,500 test molecules the old vector tracked topological distance from
        # atom 0 (Spearman -0.51, negative in 99.4% of molecules; the top-attention atom lay
        # within 2 bonds of atom 0 in 96.9% of cases), so it mostly encoded local geometry
        # around atom 0 rather than any molecule-level signal.
        for i in range(sample_size):
            bos_pos = (src_tokens[i] == self.bos_idx).nonzero(as_tuple=True)[0][0]
            cls_attn = attention_output_mean[i][bos_pos][atom_mask[i]]
            # Softmax was normalized over the FULL sequence; dropping the bos/eos columns
            # leaves a sum < 1 (measured mean ~0.885, range 0.64-0.96, differing per molecule).
            # Renormalize over atoms so values are comparable across molecules.
            # Delete this line if you need the raw attention mass instead.
            cls_attn = cls_attn / cls_attn.sum().clamp_min(1e-12)
            attention_output_list.append(cls_attn.data.cpu().numpy())

        # inverse-transform back to the original scale (if standardization was applied during training)
        if self.task.mean and self.task.std:
            targets_mean = reg_output.new_tensor(self.task.mean)
            targets_std  = reg_output.new_tensor(self.task.std)
            reg_output = reg_output * targets_std + targets_mean

        logging_output = {
            "predict":  reg_output.view(-1, self.args.num_classes).data,
            "target":   sample["target"]["finetune_target"].view(-1, self.args.num_classes).data,
            "smi_name": sample["smi_name"],
            "sample_size": sample_size,
            # "num_task": self.args.num_classes,
            # "conf_size": self.args.conf_size,
            "bsz":      sample["target"]["finetune_target"].size(0),
            "attention": attention_output_list,
        }

        return 0, sample_size, logging_output


@register_loss("unimol_infer_VS")
class UniMolInferVSLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.padding_idx = task.dictionary.pad()
        self.bos_idx = task.dictionary.bos()
        self.eos_idx = task.dictionary.eos()

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        net_output = model(
            **sample["net_input"],
            features_only=True,
            classification_head_name=self.args.classification_head_name,
        )
        logit_output = net_output[0]

        attention_output_list = []
        attention_output = net_output[-1] # last model output is the attention weights
        input_key = "net_input"
        src_tokens = sample[input_key]["src_tokens"] # shape [bsz, seq_len]
        # Column mask: real atom tokens only (neither pad, bos, nor eos). COLUMNS only --
        # the query row is [CLS], located separately below.
        atom_mask = (src_tokens.ne(self.padding_idx) & src_tokens.ne(self.bos_idx) & src_tokens.ne(self.eos_idx))

        sample_size = sample[input_key]["src_tokens"].size(0)

        attention_output_mean = attention_output.mean(dim=1) # shape [bsz, seq_len, seq_len]; attention_output shape is [bsz, num_heads, seq_len, seq_len]
        # Take the [CLS] (= bos) attention row. The molecule-level representation is read out
        # from encoder_rep[:, 0] ([CLS]) and fed to the FFN head, so the [CLS] row is by
        # definition "which atoms the model attends to when forming its prediction".
        #
        # NOTE (bug fixed here): the previous code masked rows AND columns with a mask that
        # already excludes bos, then took [0] -- which was therefore the FIRST HEAVY ATOM's
        # row, a chemically arbitrary reference fixed by SMILES atom ordering, not [CLS].
        # Measured on 1,500 test molecules the old vector tracked topological distance from
        # atom 0 (Spearman -0.51, negative in 99.4% of molecules; the top-attention atom lay
        # within 2 bonds of atom 0 in 96.9% of cases), so it mostly encoded local geometry
        # around atom 0 rather than any molecule-level signal.
        for i in range(sample_size):
            bos_pos = (src_tokens[i] == self.bos_idx).nonzero(as_tuple=True)[0][0]
            cls_attn = attention_output_mean[i][bos_pos][atom_mask[i]]
            # Softmax was normalized over the FULL sequence; dropping the bos/eos columns
            # leaves a sum < 1 (measured mean ~0.885, range 0.64-0.96, differing per molecule).
            # Renormalize over atoms so values are comparable across molecules.
            # Delete this line if you need the raw attention mass instead.
            cls_attn = cls_attn / cls_attn.sum().clamp_min(1e-12)
            attention_output_list.append(cls_attn.data.cpu().numpy())
        
        probs = F.softmax(logit_output.float(), dim=-1).view(
            -1, logit_output.size(-1)
        )
        logging_output = {
            "prob": probs.data,
            "target": sample["target"]["finetune_target"].view(-1).data,
            "smi_name": sample["smi_name"],
            "sample_size": sample_size,
            "bsz": sample["target"]["finetune_target"].size(0),
            "attention": attention_output_list ## attention weights!!
        }
        
        return 0, sample_size, logging_output
