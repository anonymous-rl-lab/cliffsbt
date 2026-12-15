# Narrow signal runtime

This is a NumPy adaptation of the selected TorchSig v2.1.1 kernels used by the
bundled experiments, not the standard installed TorchSig distribution. The
numerical function bodies come from the supplied source bundle; this packaging
pass has not validated them against an installed TorchSig wheel. Upstream commit,
source SHA256, packaging changes and license provenance are recorded alongside.
The upstream MIT license is retained in LICENSE.md.

Use from the repository root:

    from vendor.torchsig_source_runtime import install_runtime
    install_runtime()
    from torchsig.signals.builders.constellation import constellation_modulator

Call the installer only while explicitly running an experiment. Importing the
package does not install any compatibility module or generate signals. The
installer restores real PyTorch after the narrow source runtime registers its
signal namespace, is idempotent for its own namespace, and refuses to replace
an independently imported TorchSig package. All experiment families share this
single runtime. It supports only the kernels and parameter surface used here.
