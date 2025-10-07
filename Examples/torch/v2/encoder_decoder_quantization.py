# -*- mode: python -*-
# =============================================================================
#  @@-COPYRIGHT-START-@@
#
#  Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
#
#  Redistribution and use in source and binary forms, with or without
#  modification, are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice,
#     this list of conditions and the following disclaimer.
#
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#  3. Neither the name of the copyright holder nor the names of its contributors
#     may be used to endorse or promote products derived from this software
#     without specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
#  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
#  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
#  CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
#  SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
#  INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
#  CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
#  ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
#  POSSIBILITY OF SUCH DAMAGE.
#
#  SPDX-License-Identifier: BSD-3-Clause
#
#  @@-COPYRIGHT-END-@@
# =============================================================================

"""
Encoder-Decoder Quantization Workflow with AIMET

This script demonstrates how to quantize an encoder-decoder architecture using AIMET's
QuantizationSimModel. It shows a complete workflow including:

1. Creating separate QuantizationSimModel instances for encoder and decoder
2. Aligning quantizers between the two models to ensure compatible encodings
3. Running calibration (compute_encodings) on both models
4. Training the models end-to-end with aligned quantizers
5. Exporting both models separately to ONNX with their encodings files

The key concept demonstrated here is quantizer sharing: by assigning the same quantizer
object to the encoder's output and decoder's input, we ensure that their quantization
encodings are aligned, which is critical for encoder-decoder architectures.
"""

import os
import tempfile
import torch
import torch.nn as nn
from aimet_torch.v2.quantsim import QuantizationSimModel


class SimpleEncoder(nn.Module):
    """
    A simple encoder network that takes an input and produces an encoded representation.
    """

    def __init__(self, input_dim=128, hidden_dim=64, output_dim=32):
        super(SimpleEncoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu2 = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        return x


class SimpleDecoder(nn.Module):
    """
    A simple decoder network that takes the encoded representation and produces output.
    """

    def __init__(self, input_dim=32, hidden_dim=64, output_dim=10):
        super(SimpleDecoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        return x


def main():
    print("=" * 80)
    print("Encoder-Decoder Quantization Workflow with AIMET")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}\n")

    encoder = SimpleEncoder(input_dim=128, hidden_dim=64, output_dim=32).to(device)
    decoder = SimpleDecoder(input_dim=32, hidden_dim=64, output_dim=10).to(device)

    encoder.eval()
    decoder.eval()

    print("Step 1: Creating separate QuantizationSimModel instances")
    print("-" * 80)

    dummy_encoder_input = torch.randn(1, 128).to(device)
    dummy_decoder_input = torch.randn(1, 32).to(device)

    encoder_sim = QuantizationSimModel(
        encoder,
        dummy_input=dummy_encoder_input,
        default_output_bw=8,
        default_param_bw=8,
    )

    decoder_sim = QuantizationSimModel(
        decoder,
        dummy_input=dummy_decoder_input,
        default_output_bw=8,
        default_param_bw=8,
    )

    print(
        f"Created encoder QuantizationSimModel with {sum(p.numel() for p in encoder_sim.model.parameters())} parameters"
    )
    print(
        f"Created decoder QuantizationSimModel with {sum(p.numel() for p in decoder_sim.model.parameters())} parameters"
    )

    print("\nStep 2: Aligning quantizers between encoder and decoder")
    print("-" * 80)

    encoder_output_quantizer = encoder_sim.model.relu2.output_quantizers[0]
    print(f"Encoder output quantizer: {encoder_output_quantizer}")

    decoder_sim.model.fc1.input_quantizers[0] = encoder_output_quantizer
    print(f"Shared quantizer with decoder input")
    print(f"Decoder input quantizer: {decoder_sim.model.fc1.input_quantizers[0]}")
    print(
        "Quantizers are now aligned: decoder input will use same encodings as encoder output"
    )

    print("\nStep 3: Computing encodings (calibration)")
    print("-" * 80)

    num_calibration_batches = 10
    batch_size = 32

    def calibrate_encoder(model):
        """Forward pass callback for encoder calibration"""
        for _ in range(num_calibration_batches):
            calibration_input = torch.randn(batch_size, 128).to(device)
            with torch.no_grad():
                _ = model(calibration_input)

    def calibrate_decoder(model, encoder_model):
        """Forward pass callback for decoder calibration using encoder outputs"""
        for _ in range(num_calibration_batches):
            calibration_input = torch.randn(batch_size, 128).to(device)
            with torch.no_grad():
                encoder_output = encoder_model(calibration_input)
                _ = model(encoder_output)

    print("Calibrating encoder...")
    encoder_sim.compute_encodings(calibrate_encoder)

    print("Calibrating decoder...")
    decoder_sim.compute_encodings(
        lambda model: calibrate_decoder(model, encoder_sim.model)
    )

    print("Calibration complete. Quantization encodings have been computed.")

    print("\nStep 4: Training end-to-end with quantization")
    print("-" * 80)

    encoder_sim.model.train()
    decoder_sim.model.train()

    all_params = list(encoder_sim.model.parameters()) + list(
        decoder_sim.model.parameters()
    )
    optimizer = torch.optim.Adam(all_params, lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    num_training_batches = 50
    print(f"Training for {num_training_batches} batches...")

    for batch_idx in range(num_training_batches):
        train_input = torch.randn(batch_size, 128).to(device)
        train_target = torch.randint(0, 10, (batch_size,)).to(device)

        optimizer.zero_grad()

        encoded = encoder_sim.model(train_input)
        output = decoder_sim.model(encoded)

        loss = loss_fn(output, train_target)
        loss.backward()
        optimizer.step()

        if (batch_idx + 1) % 10 == 0:
            print(
                f"  Batch {batch_idx + 1}/{num_training_batches}, Loss: {loss.item():.4f}"
            )

    print("Training complete!")

    encoder_sim.model.eval()
    decoder_sim.model.eval()

    print("\nStep 5: Exporting models to ONNX with encodings")
    print("-" * 80)

    with tempfile.TemporaryDirectory() as export_dir:
        print(f"Export directory: {export_dir}")

        print("\nExporting encoder...")
        encoder_sim.export(
            path=export_dir,
            filename_prefix="encoder",
            dummy_input=dummy_encoder_input,
        )

        encoder_onnx_path = os.path.join(export_dir, "encoder.onnx")
        encoder_encodings_path = os.path.join(export_dir, "encoder.encodings")

        if os.path.exists(encoder_onnx_path):
            print(f"  ✓ Encoder ONNX model exported: {encoder_onnx_path}")
            print(f"    File size: {os.path.getsize(encoder_onnx_path)} bytes")
        else:
            print(f"  ✗ Encoder ONNX export failed")

        if os.path.exists(encoder_encodings_path):
            print(f"  ✓ Encoder encodings exported: {encoder_encodings_path}")
            print(f"    File size: {os.path.getsize(encoder_encodings_path)} bytes")
        else:
            print(f"  ✗ Encoder encodings export failed")

        print("\nExporting decoder...")
        decoder_sim.export(
            path=export_dir,
            filename_prefix="decoder",
            dummy_input=dummy_decoder_input,
        )

        decoder_onnx_path = os.path.join(export_dir, "decoder.onnx")
        decoder_encodings_path = os.path.join(export_dir, "decoder.encodings")

        if os.path.exists(decoder_onnx_path):
            print(f"  ✓ Decoder ONNX model exported: {decoder_onnx_path}")
            print(f"    File size: {os.path.getsize(decoder_onnx_path)} bytes")
        else:
            print(f"  ✗ Decoder ONNX export failed")

        if os.path.exists(decoder_encodings_path):
            print(f"  ✓ Decoder encodings exported: {decoder_encodings_path}")
            print(f"    File size: {os.path.getsize(decoder_encodings_path)} bytes")
        else:
            print(f"  ✗ Decoder encodings export failed")

        print("\n" + "=" * 80)
        print("Workflow complete!")
        print("=" * 80)
        print("\nKey takeaways:")
        print(
            "1. Created separate QuantizationSimModel instances for encoder and decoder"
        )
        print(
            "2. Aligned quantizers by sharing the encoder output quantizer with decoder input"
        )
        print("3. Calibrated both models with representative data")
        print("4. Trained end-to-end with quantization-aware training")
        print("5. Exported both models separately with their encodings")
        print(
            "\nThe encoder and decoder can now be deployed separately to quantized runtimes"
        )
        print("while maintaining compatible quantization encodings at their interface.")


if __name__ == "__main__":
    main()
