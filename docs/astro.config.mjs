import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://nawfel-9.github.io',
  base: '/DepthDrive',
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: "DepthDrive",
      description: "Distance and speed of road users from a single camera, on NVIDIA Jetson.",
      logo: { src: './src/assets/mark.svg', alt: '' },
      locales: {
        root: { label: 'English', lang: 'en' },
        fr: { label: 'Français', lang: 'fr' },
      },
      favicon: '/favicon.svg',
      social: [{ icon: 'github', label: 'Source code', href: 'https://github.com/Nawfel-9/DepthDrive' }],
      customCss: [
        '@fontsource-variable/stix-two-text/wght.css',
        '@fontsource-variable/stix-two-text/wght-italic.css',
        '@fontsource-variable/ibm-plex-sans/wght.css',
        '@fontsource/ibm-plex-mono/400.css',
        'katex/dist/katex.min.css',
        './src/styles/report.css',
      ],
      sidebar: [
        {
          label: "Report", translations: { fr: "Rapport" },
          items: [
            { label: "Summary", translations: { fr: "Résumé" }, slug: "index" },
            { label: "1  From image to distance", translations: { fr: "1  De l’image à la distance" }, slug: "report/pipeline" },
            { label: "2  Speed", translations: { fr: "2  Vitesse" }, slug: "report/speed" },
            { label: "3  Tests", translations: { fr: "3  Tests" }, slug: "report/tests" },
            { label: "4  Discussion", translations: { fr: "4  Discussion" }, slug: "report/discussion" },
          ],
        },
        {
          label: "Using the project", translations: { fr: "Utiliser le projet" },
          items: [
            { label: "Install and run", translations: { fr: "Installer et lancer" }, slug: "guide/install" },
            { label: "Code and settings", translations: { fr: "Code et réglages" }, slug: "guide/code" },
          ],
        },
      ],
    }),
  ],
});
