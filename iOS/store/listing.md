# The App Store page

What App Store Connect asks for, with its limits. Only say what the app does today.

| Field | Text |
|---|---|
| Name (30) | Cagentic |
| Subtitle (30) | Your computer's AI, in hand |
| Category | Productivity; second: Developer Tools |
| Price | Free, no purchases |
| Keywords (100) | ai,assistant,ollama,local,llm,chat,private,model,agent,self hosted,offline,remote,coding,files |
| Support URL | https://cagentic.vercel.app/support |
| Marketing URL | https://cagentic.vercel.app |
| Privacy Policy URL | https://cagentic.vercel.app/privacy |

**Promotional text (170).** Talk to the assistant on your own computer, from the sofa or from the train. Your models, your files, your chats.

**Description (4000).**

Cagentic is an AI assistant that runs on your own computer. This app is how you talk to it from your iPhone.

Ask for something and watch it work: it reads your files, writes code, looks things up and runs commands on your computer. Before it changes anything, your phone asks you.

WHAT YOU CAN DO
• Carry on any chat you began on your computer, or start a new one
• Watch replies arrive, with every step it took
• Allow or refuse an action before it happens
• See what it changed in a file, and undo it
• Send photos and files from your phone
• Choose the model and how hard it should think
• Connect more than one computer

PRIVATE BY DESIGN
• No account, no ads, no tracking
• The app connects straight to your computer, encrypted. There is no server in between.
• With a model that runs on your computer, your messages never leave your own devices. If you choose a cloud model you set up yourself, the app asks you before the first message.

WHAT YOU NEED
• Cagentic on a Windows PC, a Mac or Linux. It is free and open source: cagentic.vercel.app
• At home, the same Wi-Fi. Elsewhere, the free app Tailscale on both.

No computer at hand? The demo shows how it works. Its answers were written beforehand.

**Screenshots (6.9 inches, 1320 x 2868).** `screenshots.py` beside this file makes them from the pictures of the workflow
"iPhone app". They show the demo, so nobody's chats are in them.

## App Privacy

"Data Not Collected." Nothing reaches the developer: the app talks to the person's own computer only.

## Age rating

The model can say anything a person's own model says, and nobody filters it, so answer the questions
about generative AI and unrestricted content truthfully instead of picking the lowest rating. The app
has no web browser, no contact between users, no gambling and no purchases.

## Export compliance

Only the encryption that comes with iOS (TLS, a hash). `ITSAppUsesNonExemptEncryption` is NO.

## Notes for App Review

> Cagentic for iPhone is the remote for Cagentic, a free and open-source assistant that the user runs on their own computer (https://github.com/Darthness2/Cagentic).
>
> To review without a computer: open the app and tap "Try the demo". No sign-in is needed. Tap "Tidy up my Downloads folder" to see how the app asks before the assistant acts, and "Compare my last four weeks of running" for a chart. The demo's replies are scripted, and the app says so.
>
> To review with a computer: install Cagentic from the link above, open Settings > Devices, turn on "Cagentic for iPhone", choose "Show QR code", and scan it in the app. Both devices have to be on the same Wi-Fi.
>
> Local network access is used to reach that computer. The camera scans the QR code and takes photos for a message. App Transport Security has exceptions for private address ranges only, because a home computer can't have a certificate from a public authority; the app accepts only the certificate whose fingerprint was in the QR code.
>
> The app itself sends nothing to an AI company. If the user set up OpenAI or Anthropic on their computer and picks such a model, the app names the company and what is sent, and asks for permission first.

Contact details for the review are typed into App Store Connect and never written here: this repository is public.

## Screenshots

6.9 inch, from the demo, made by the "iPhone app" workflow (`iphone-pictures`): the approval, the reply, the chart, the chats, the models.
