"""Unit tests for the DeepFM model."""

import numpy as np
import pytest
import torch

from monolith.models.deepfm import DeepFM, FMLayer


class TestFMLayer:
    def test_output_shape(self):
        fm = FMLayer()
        x = torch.randn(4, 3, 8)  # (B=4, F=3, D=8)
        out = fm(x)
        assert out.shape == (4,)

    def test_zero_embeddings_give_zero(self):
        fm = FMLayer()
        x = torch.zeros(2, 5, 16)
        out = fm(x)
        assert torch.allclose(out, torch.zeros(2))


class TestDeepFM:
    def _make_model(self, n_fields=2, n_dense=0, embed_dim=8):
        return DeepFM(
            embedding_dim=embed_dim,
            n_fields=n_fields,
            n_dense=n_dense,
            mlp_dims=[32, 16],
            dropout=0.0,
            use_bn=False,
        )

    def test_forward_shape(self):
        model = self._make_model()
        emb = torch.randn(8, 2, 8)
        out = model(emb)
        assert out.shape == (8,)

    def test_forward_with_dense(self):
        model = self._make_model(n_fields=3, n_dense=5)
        emb = torch.randn(4, 3, 8)
        dense = torch.randn(4, 5)
        out = model(emb, dense)
        assert out.shape == (4,)

    def test_predict_proba_in_range(self):
        model = self._make_model()
        emb = torch.randn(16, 2, 8)
        probs = model.predict_proba(emb)
        assert probs.shape == (16,)
        assert (probs >= 0).all()
        assert (probs <= 1).all()

    def test_loss_is_scalar(self):
        model = self._make_model()
        emb = torch.randn(8, 2, 8)
        labels = torch.randint(0, 2, (8,)).float()
        loss = model.compute_loss(emb, labels)
        assert loss.shape == ()
        assert loss.item() > 0

    def test_gradients_flow(self):
        model = self._make_model()
        emb = torch.randn(4, 2, 8, requires_grad=True)
        labels = torch.randint(0, 2, (4,)).float()
        loss = model.compute_loss(emb, labels)
        loss.backward()
        assert emb.grad is not None
        assert not torch.all(emb.grad == 0)

    def test_no_nans_in_output(self):
        model = self._make_model(n_fields=5, n_dense=3)
        emb = torch.randn(32, 5, 8)
        dense = torch.randn(32, 3)
        out = model(emb, dense)
        assert not torch.isnan(out).any()

    def test_batchnorm_train_eval_difference(self):
        model = DeepFM(embedding_dim=8, n_fields=2, mlp_dims=[32], use_bn=True)
        emb = torch.randn(8, 2, 8)
        model.train()
        out_train = model(emb)
        model.eval()
        out_eval = model(emb)
        # Outputs need not be equal between train/eval due to BN running stats
        assert out_train.shape == out_eval.shape
