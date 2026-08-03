/**
 * Seal the app bundle with a proper ad-hoc signature after electron-builder packs it.
 *
 * WHY THIS EXISTS. `build.mac.identity: null` tells electron-builder not to sign, and what
 * it leaves behind is not merely "unsigned" — the bundle has NO `_CodeSignature` directory
 * at all, so its seal is malformed rather than absent. macOS does not treat those the same:
 *
 *     unsealed bundle -> spctl: "notarization indicates this code has been revoked"
 *                        Finder: "Malware Blocked ... it contains malware"   (no way past)
 *     ad-hoc sealed   -> spctl: "rejected"
 *                        Finder: the ordinary unidentified-developer dialog  (user can allow)
 *
 * Measured on this project's own build: running `codesign --force --deep --sign -` changed
 * the verdict from the first to the second, with no certificate involved. That is the whole
 * point — it costs nothing and turns an unopenable build into one a user can actually run.
 *
 * This is NOT a substitute for real distribution signing. A Developer ID certificate plus
 * notarization is still what removes the warning entirely; this only stops macOS calling an
 * honest build malware. When `identity` is set to a real certificate, electron-builder signs
 * properly and this hook stays out of the way.
 */
"use strict";

const { execFileSync } = require("node:child_process");
const path = require("node:path");

exports.default = async function afterPack(context) {
  if (context.electronPlatformName !== "darwin") return;

  // A real identity means electron-builder already signed it correctly — re-signing here
  // would strip that and replace a distributable signature with an ad-hoc one.
  const identity = context.packager.platformSpecificBuildOptions.identity;
  if (identity) {
    console.log("[afterPack] identity configured — leaving electron-builder's signature");
    return;
  }

  const appName = context.packager.appInfo.productFilename;
  const appPath = path.join(context.appOutDir, `${appName}.app`);

  try {
    // --deep is deprecated for DISTRIBUTION signing, but it is the correct tool for
    // sealing every nested helper in one pass with an ad-hoc identity.
    execFileSync("codesign", ["--force", "--deep", "--sign", "-", appPath],
                 { stdio: "inherit" });
    console.log(`[afterPack] ad-hoc sealed ${appName}.app`);
  } catch (err) {
    // Never fail the build over this: an unsealed build is still a build, and the
    // developer needs the artefact more than they need this guarantee.
    console.warn(`[afterPack] ad-hoc signing failed (${err.message}); the app will be `
      + "reported as malware by Gatekeeper until it is signed");
  }
};
