import {defineTheme} from '@astryxdesign/core/theme';
import {neutralTheme} from '@astryxdesign/theme-neutral/built';

// The original vw-brain palette (paper, ink, coral) on top of Neutral.
// Each pair is [light, dark]; the light values are the ones the app shipped with.
const fonts = {
  '--font-family-body': 'var(--font-dm-sans, "DM Sans"), -apple-system, "Segoe UI", Roboto, sans-serif',
  '--font-family-heading': 'var(--font-playfair, "Playfair Display"), Georgia, serif',
  '--font-family-code': 'var(--font-dm-mono, "DM Mono"), ui-monospace, Consolas, monospace',
};

export const vwBrainTheme = defineTheme({
  name: 'vw-brain',
  extends: neutralTheme,
  tokens: {
    // Surfaces
    '--color-background-body': ['#f7f6f1', '#1b1c1a'],
    '--color-background-surface': ['#fffefa', '#232522'],
    '--color-background-card': ['#fffefa', '#232522'],
    '--color-background-popover': ['#fffefa', '#2a2c29'],
    '--color-background-muted': ['#efefe8', '#2a2c29'],

    // Text and icons
    '--color-text-primary': ['#202321', '#f2f1ec'],
    '--color-text-secondary': ['#6b6f6a', '#a6a9a2'],
    '--color-text-disabled': ['#a5a8a1', '#5c5f5a'],
    '--color-text-accent': ['#c24a38', '#f4917f'],
    '--color-icon-primary': ['#202321', '#f2f1ec'],
    '--color-icon-secondary': ['#747873', '#a6a9a2'],
    '--color-icon-accent': ['#d95745', '#ee705b'],

    // Coral accent
    '--color-accent': ['#d95745', '#ee705b'],
    '--color-accent-muted': ['#fbe1db', '#5a2e26'],
    '--color-on-accent': ['#ffffff', '#1b1c1a'],

    // Lines
    '--color-border': ['#e4e4dc', '#ffffff1a'],
    '--color-border-emphasized': ['#d6d6cc', '#4a4c47'],
    '--color-border-control': ['#a5a8a1', '#6c6f69'],

    // Type: DM Sans body, Playfair Display headings, DM Mono code.
    // The font files are loaded by next/font in the root layout.
    ...fonts,
  },
  components: {
    // Inline citation numbers read as quiet footnotes: small, muted, and centred on the text's
    // capital height. On the plain baseline the 16px badge hangs below the words (its centre sat
    // 3px above the baseline, the capitals' centre is 5px above), so it is lifted 2px to match,
    // instead of riding high as a 20px superscript that stretches the line.
    citation: {
      'variant:number': {
        height: '16px',
        minWidth: '16px',
        paddingInline: '4px',
        marginInlineStart: '2px',
        fontSize: '10px',
        lineHeight: '16px',
        fontWeight: '600',
        verticalAlign: '2px',
        backgroundColor: 'var(--color-background-muted)',
        color: 'var(--color-text-secondary)',
        boxShadow: 'inset 0 0 0 1px var(--color-border)',
      },
    },
  },
  // Neutral re-sets its own fonts on small touch screens; keep ours there too.
  adaptations: {
    rules: [{when: {width: {below: 'lg'}, pointer: 'coarse'}, value: {tokens: fonts}}],
  },
});
