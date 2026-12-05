"use client";

import Image from "next/image";
import { HStack } from "@astryxdesign/core/Layout";
import { Link } from "@astryxdesign/core/Link";
import { Section } from "@astryxdesign/core/Section";
import { Text } from "@astryxdesign/core/Text";

// "Powered by VisionWrapper": a full-width strip under the whole app, linking to visionwrapper.com.
// Logo files are 369×72 and trimmed; the wordmark baseline sits 17/72 up from the image
// bottom, so dropping the inline image by that much puts the wordmark on the text baseline.
// Kept slim: a 16px logo beside small text in a thin strip.
const LOGO_HEIGHT = 16;
const LOGO_BASELINE_DROP = -(LOGO_HEIGHT * 17) / 72;

export function VisionWrapperCredit({ mode }: { mode: "light" | "dark" }) {
  return (
    <Section variant="muted" dividers={["top"]} padding={0} width="100%">
      <HStack as="footer" hAlign="center" paddingBlock={1.5} paddingInline={4}>
        <Link
          href="https://visionwrapper.com"
          target="_blank"
          rel="noopener noreferrer"
          label="Powered by VisionWrapper (opens visionwrapper.com in a new tab)"
          color="secondary"
          size="xsm"
          weight="medium"
        >
          <Text type="inherit" color="inherit">Powered by</Text>{" "}
          <Image
            src={mode === "dark" ? "/brand/visionwrapper-logo-white.png" : "/brand/visionwrapper-logo-black.png"}
            alt=""
            width={369}
            height={72}
            style={{ height: LOGO_HEIGHT, width: "auto", display: "inline", verticalAlign: LOGO_BASELINE_DROP, opacity: 0.7 }}
          />
        </Link>
      </HStack>
    </Section>
  );
}
