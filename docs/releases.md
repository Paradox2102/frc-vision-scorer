# Parallax releases

The first four-part release number is **2026.1.0.0**. A stable GitHub Release uses the tag `vYEAR.MAJOR.MINOR.PATCH`. The launcher, CLI and scorer read the version in [pyproject.toml](../pyproject.toml).

## Install or update

Check the [published releases](https://github.com/Paradox2102/frc-vision-scorer/releases) first. Until the first four-part tag and package are published, use the [main checkout](../README.md#get-the-code) and build locally. To start from a published tag, substitute its number below.

```bash
version=2026.1.0.0
git lfs install
git clone --branch "v$version" https://github.com/Paradox2102/frc-vision-scorer.git
cd frc-vision-scorer
./parallax --version
```

Stop all scorers using this checkout. Save your launcher settings and choose **Check for updates**. Review the release notes, then select **Download & install**. The equivalent CLI commands are

```bash
./parallax update
./parallax update --install
```

The first command only checks. The second downloads the latest newer stable release and applies it automatically. Startup updates are off by default. In the desktop or web launcher, [Updates on startup](../launcher/README.md#updates-and-support) can check for a release or install it automatically once per launcher session. The preference applies only to the current checkout. The updater checks the saved scorer port and takes an exclusive lock while installing on Linux and macOS. This also protects active launcher-managed scorers on other ports. Stop any processes started outside the launcher yourself.

The launcher and scorer share the same checkout. Quit and reopen the launcher after installation. Run diagnostics, use **Repair dependencies** if the pins changed, or rebuild or pull the matching image for Docker.

The updater checks the official origin, numeric version, GitHub commit ID, downloaded tag and project metadata. It fetches LFS objects before a fast-forward. It refuses tracked edits, feature branches, divergent history and file conflicts. It never resets your checkout. For a fork, a shallow clone without common history, or an older release, use a separate clone and keep your existing checkout and match data. Back up your SQLite database and uploads before switching versions.

## Studio client

For tags that publish `parallax-studio.tar.gz`, download it from the GitHub release matching the checkout. Extract it from the checkout root while the scorer is stopped. The archive contains the tested browser shell and static assets. No Node runtime is needed to serve them.

```bash
mkdir -p frontend/dist/client
tar -xzf parallax-studio.tar.gz -C frontend/dist/client
```

The launcher updater does not refresh ignored build output. Replace Studio after each update or [build it locally](installation.md#studio-for-event-watch-and-cloud-runs) from matching source. Start the scorer and verify that `/admin` opens **Event watch**.

## GPU runtime images

The [Docker guide](../deploy/docker/README.md) covers local builds and GPU setup. For a published release, use its exact image tag. In the tagged checkout, choose the export matching your GPU.

```bash
# NVIDIA
export PARALLAX_IMAGE="ghcr.io/paradox2102/frc-vision-scorer:$(./parallax --version)"
# AMD x86-64
export PARALLAX_ROCM_IMAGE="ghcr.io/paradox2102/frc-vision-scorer:$(./parallax --version)-rocm"

./parallax install --runtime docker
./parallax doctor --runtime docker --models
./parallax start --runtime docker
```

With the selected variable set in the shell or checkout's `.env`, **Pull image** fetches the configured image. Change the tag after a source update. Unset the variable to build locally. The image contains runtime dependencies. Compose mounts the application source, Git LFS models and local configuration from the host. A standalone `docker run` without those mounts cannot start the scorer.

## Publish a release

To supply the GitHub Release body, commit Markdown at `docs/releases/<version>.md` before tagging, as in [2026.1.0.0](releases/2026.1.0.0.md). Omit the leading `v` from the filename. The workflow sets the title and uses the file as the full release notes. If the tagged commit has no matching file, GitHub generates notes with the Docker image names at the top.

1. Set the [version](../README.md#release-numbering) in `pyproject.toml`, merge the reviewed changes to main, and check [CPU regressions and GPU results](testing.md). Verify the native and Docker paths you intend to advertise.
2. From that clean commit, create and push the release tag once.

   ```bash
   tag="v$(./parallax --version)"
   git tag -a "$tag" -m "Parallax $tag"
   git push origin "$tag"
   ```

3. Watch [Publish Parallax](../.github/workflows/release.yml). Only matching version tags qualify. The workflow checks the version and runs CPU tests, then builds on native Linux AMD64 and ARM64 runners. It pushes NVIDIA architecture tags and a separate AMD x86-64 `-rocm` tag, assembles the NVIDIA image index, and creates the GitHub Release. A partial build can leave architecture tags. The updater only sees published releases.
4. Verify both architectures with `docker buildx imagetools inspect ghcr.io/paradox2102/frc-vision-scorer:2026.1.0.0`, substituting the release number. Check a pull from a clean client. Verify GHCR package visibility and repository access if a pull requires authentication. The workflow needs write access to packages and releases. It does not change package visibility.

An image build checks imports. GPU inference on a particular architecture requires a separate test on that hardware. The image is large. Check runner disk space if the NVIDIA base fails to unpack.
