# Changelog

Notable changes, newest first. Versions follow [semantic versioning](https://semver.org).
The version lives in `cagentic/__init__.py`; a `v*` tag matching it is what
publishes a release.

## Unreleased

- **Inkling 2 answers.** Downloaded from Hugging Face, it ended every reply before the first word ("The
  model stopped without writing an answer"): the download tells Ollama to stop at the marks with which
  Inkling begins. Cagentic puts that right for every model it happens to, with nothing to download again.
- Asking again after an empty reply no longer says that an old reply is back when there was none.
- A page left open on a phone loads itself again after the app was updated, once nobody is using it.
  It went on as the old version, without the new progress display for one.

## 0.8.5.2 — 2027-01-02

**The first reply of a model on your computer comes much sooner.**

- **Much less to read before the first word.** A new chat starts with the tools that everyday requests
  take. Chrome, GitHub, your notes and the others come in when a message asks for them, or when the
  model looks for them, which costs one longer wait in that chat. With every group of tools switched
  on, a local model reads less than half of what it did. Cloud models get everything as before.
- **Models that missed the graphics chip for want of room are loaded again so that they fit** (Mac and
  Windows). Cagentic takes a smaller batch, and remembers it. Where that isn't enough it shortens the
  context for that model until Cagentic is closed. A length you chose stays at 32K or more, and the chat
  says so. A batch size or a number of layers you set yourself is left alone.
- **You see how far the model has read**, in percent, and about how long it still takes (Mac and Windows).
- A Mac says when a part of a model runs on the processor, and why it is slow.

## 0.8.5.1 — 2027-01-02

- **Effort changes how long a model on your computer thinks, not only what it is told.** On Low it
  answers after a short thought, on Medium it thinks for up to about 3,000 words, and on High for
  four times that, but never so long that no room is left for the answer. Models that run with
  Magnitude were never told the effort at all.
- **Low answers short, High in full**: with reasons, exceptions and a second look at numbers.
- **Models > Installed says exactly which file you have.** The quant stands beside each name, as its
  maker calls it (IQ3_S, UD-Q4_K_XL), and a tap on a model opens the rest: exact name, where it is from,
  size, parameters, context length, format and which engine runs it. On a phone the whole name is shown.
- **On a phone, the pages about models leave the keyboard alone.** The model menu and every page of the
  Models window put the cursor in their search box, and the keyboard covered half the list. It comes
  when you tap the box.

## 0.8.5 — 2027-01-02

**Cagentic makes pictures, on your own computer.** Ask for one in any chat.

- **Two models to choose from**, in Models > Pictures: Z-Image Turbo for lifelike pictures, and
  FLUX.2 Klein 4B, which also changes a picture you attach or one it made before. Both are free to use
  for anything (Apache 2.0). Cagentic downloads the program they run with (stable-diffusion.cpp) along
  with the first one.
- **The picture stands in the reply**, and is saved in the folder Cagentic in your Pictures.
- **The chat model makes room by itself.** Both rarely fit on a graphics card together, so it leaves the
  memory while a picture is made and comes back for the rest of the reply.
- A download that you cancel leaves nothing behind, and Stop ends a picture at once.
- **A phone is paired once.** The code was asked for again whenever the browser had lost its cookie, and
  in every other place the page was opened in (Safari, the home screen, the sheet that another
  computer opens in). Cagentic now knows a phone again by what Tailscale says it is, and by a second
  copy of its key. Phones paired before this enter a code one last time if they come back without a
  cookie. Removing a device in Settings still shuts it out.
- Fixed: with "Load the picture part only when needed" on, a model could be left without its smaller
  copy until Cagentic was started again.

## 0.8.2 — 2027-01-01

- **Talk with Cagentic, hands-free.** The button beside the microphone starts a voice chat. It listens,
  answers aloud while the reply is still being written, and stops when you speak.
  - **Everything about it runs on your computer's processor**: no sound leaves the computer, and the
    graphics card stays free for the model. It is a download of about 830 MB, once, and it takes about
    1 GB of memory while you talk and none afterwards.
  - **It is an ordinary chat.** What you say and what it answers stand there, with the same model and
    tools. A file is still only changed after your yes on the screen; that is never taken from a voice.
  - **You can interrupt it.** A cough or "mhm" only makes it pause. "Stop" makes it stop.
  - It understands English and 24 other European languages (not Turkish yet), in ten voices to choose
    from in Settings > Voice, where it can also be removed.
  - **The microphone button uses it too**, once it is there. In the Windows app that button mostly did
    nothing useful until now.
  - Not on a phone: its browser allows no microphone at Cagentic's address.
- **Deep research.** Press the new button in the message box, or begin a message with `/research` (in
  the terminal too). Cagentic splits the question into searches, reads up to 24 pages (by the effort
  dial), looks again for what is missing, and writes a report. The numbers in it lead to the pages it
  read: the list of sources is made by Cagentic and not by the model, so no address in it is made up.
- **A search service of your choice**, in Settings > Tools under Web: Ollama (with the account it is
  signed in with, no key), Tavily, Brave Search or your own SearXNG. It is tried when you choose it. If
  it fails later, DuckDuckGo and Bing are asked and the answer says so. Without one, search works as
  before. In the terminal: `/login tavily`, `/login brave`, or `/set search.service ollama`.
- **Word, Excel, PowerPoint and PDF files.** Ask for "a letter as a Word document", "a budget in
  Excel" or "six slides about volcanoes", and the file stands under the reply, one click from being
  open. It needs no Office, no package and no internet, and small local models can do it too, because
  they only write the text. Before, they were told to write a web page or a .csv.
  - Word gets real headings, lists and tables; PowerPoint a slide for each heading, speaker notes, and
    text that gets smaller or goes on to the next slide before it runs over the edge.
  - Excel gets real numbers, amounts, per cents and dates, a sheet for each table, and formulas.
    Cagentic works the everyday ones out itself, so the sum in the reply is the one in the file.
  - "Make the title shorter" changes the file it made. One that you have changed in another program is
    never written over: the new version becomes a second file. Undo brings back the very file.
  - Not yet: pictures in the files, and Arabic, Hebrew or Hindi in a PDF (in Word they work).
- **Spreadsheets are read with their formulas.** Only what they came to was read, so "why is this total
  wrong?" could only be guessed at.
- **Run a model you already have in Ollama with Magnitude, without downloading it again.** In Models >
  Installed, the menu of a model has "Run with Magnitude", and "Run with Ollama" to go back. A
  mixture-of-experts model that is larger than the graphics card offers it in its row. Chats and settings
  that name the model go on with it, and it stays one row in every list. Shown where Magnitude is
  installed and can run the file.
- **Whether a download fits is Magnitude's own answer.** Opening a model's page asks Magnitude about each
  size, where it used to be our estimate. The estimate stands for the seconds until the answer is there, and where
  Magnitude isn't installed.
- **Shrink the context memory in Settings > Tuning > Advanced.** Ollama can keep what a model has read
  of the chat in about half or a quarter of the memory, which used to take PowerShell. Cagentic sets
  it and restarts Ollama for you, and says how much it frees with the model you have chosen: gigabytes
  with some, very little with others. Windows and Mac, with Ollama's own app.
- **The model gets its head start on your next message more reliably.** A local model reads the chat while
  you type. On a busy computer that was sometimes skipped right after a reply, and the next answer began later.
- **A phone no longer calls your PC a Mac.** "For this Mac" in the Models window came from the iPhone
  itself, whichever computer it was connected to. It now comes from the computer.
- **The phone names the computer you are on**: under the model at the top once you have more than one,
  in Models and Settings, and when it asks before something is deleted.
- Switching says that the other computer is being opened, and that you are still on this one until then.
- A Mac goes by the name in its settings. It used the one the network gave it, which can be another
  computer's.

## 0.8.1.2 — 2027-01-01

- **Models say when Magnitude runs them**: "Runs well with Magnitude", "Runs slowly with Magnitude", in
  the model menu, the Models window and the terminal.
- **Large mixture-of-experts models are no longer "Too big"** where Magnitude can read what doesn't fit in
  memory from the disk. They say "Runs slowly with Magnitude" and why. "Too big" stays for what it
  can't run either.
- **Run a model without the part that sees pictures**: Settings > Tuning > Advanced > "Load the picture part
  only when needed". Ollama keeps that part in memory all the time, 3.9 GB beside a Muse Glimmer 1.5 30B of
  10.7 GB. Turned on, it stays out until a chat has a picture, and then the model is loaded again with it.
  Nothing is downloaded again. Off unless you turn it on; only for models that run with Ollama.
- **A label no longer goes missing** in a model search when the sizes came in while the list was being made.
- **The context meter always shows its number.** Under half full it was a bare bar, and "Context 12%" came
  only with the pointer on it. On a phone it stays in the chat's menu until it is half full.
- **`profile.md` counts as memory.** The note goes along with every message, and the model now knows that
  this is what it has in front of it, corrects it when something in it is outdated, and says so when something
  you want forgotten is still written there.
- A profile that was written or changed in the middle of a chat counts from the next message. It was
  missing until a new chat.
- A note saved as "profile.md" became the file `profile.md.md`, which was not taken for the profile.

## 0.8.1.1 — 2027-01-01

**The page on a phone is made for a phone.** A window on a computer looks as it did.

- **The chat has the whole width.** The column for the logo is gone there, the buttons under a message
  stand close together, and the line with the model and the speed is no longer cut off. Copy and edit
  show under your last message; tap an older one for its own.
- **The message box is at the bottom, also in a new chat**, close to the edge of the screen. Return
  starts a new line and the button sends, after which the keyboard goes away and doesn't come back by
  itself.
- **The page makes room for the keyboard**, so the message box and the top row both stay in sight.
- **Swipe right for your chats**, and left to put them away. New chat has a button at the top.
- **Settings is a list of pages with a way back**, and Settings, Models and Search fill the screen.
  Keyboard shortcuts and other things that a phone doesn't have are left out there.
- Larger text in menus, lists and settings.
- A button you tapped no longer stays lit, and Safari no longer zooms in on a field.
- The context meter is in the chat's menu, and under the message box once it is half full.

## 0.8.1 — 2027-01-01

- **Cagentic on your phone.** Turn on "Open Cagentic on your phone" in Settings > Devices, open the
  address it shows in the phone's browser, and enter a code once. It goes through
  [Tailscale](https://tailscale.com), which has to be on the computer and the phone: the
  connection is encrypted, and Cagentic listens on that address only, not on your Wi-Fi.
- **Switch between your computers on the phone.** With Cagentic open to your phone on more than one,
  the sidebar names the one you are on and lists the others. Each is paired once, and nothing of one
  goes to another.
- **Reasoning stays the way you left it.** What you opened or folded is still so when you come back to
  the chat, also in the middle of a reply.
- "Download it", "Try again" and the other buttons under a failed reply did nothing when pressed right
  away.
- `/token`, in the app and in the terminal, gives a code for that as well.
- With `gateway.lan` set by hand, a device on the same network could get the app's own key by calling the
  computer "localhost". Only this computer gets it now.
- On a phone, Settings > Connections shows what is connected and says that connecting is done on the
  computer. Signing in to a service opens a page there.

## 0.8.0 — 2027-01-01

- **Notion, Linear, Todoist and eleven more connect with one click.** Settings has a page for it,
  Connections, and the sidebar a button that opens it. You sign in on the service's own page in your
  browser. There is no key to find and nothing to install. In a terminal it is `/mcp connect notion`,
  and you can also just ask for it in a chat.
- **GitHub connects with one click where Git or GitHub's own program is signed in** on this computer.
  A token can still be pasted.
- **The model uses a connected service by itself.** Its tools stand beside Cagentic's own ones, where
  the model had to ask for a list and go through a second tool before. When your services have
  more tools than the model's context has room for, it gets as many as fit and looks up the rest.
- **Small models get to the answer.** Qwen3 4B searched Notion, listed what it had found and asked
  whether it should open a page. Now it opens the page and answers from it. An id it made up, such as
  "your_page_id", is never sent.
- **Looking something up in a service you connected from that page no longer asks.** Creating,
  changing, sending and deleting still do, each time, and so does everything of a server you added
  yourself.
- **It no longer says that it can reach Notion or GitHub when nothing is connected.** It offers to
  connect the service instead.
- A service whose sign-in has run out says so, and has a button to sign in again.
- **Cagentic talks better.** The instructions every model gets are written anew: answers as long as the
  question needs, feelings before advice, one question back at most, nothing said twice, and no offers
  of more help at the end. How well a model keeps to them still depends on the model.
- **No second "I'm doing well, thanks" in one reply.** The model greeted you before a web search and
  again after it. It is now told that what it wrote before a search is already on your screen.
- **It knows what Cagentic can do.** It said that Cagentic is "locked to one local model". Now it knows
  that each chat can have another one, and it is told to look up a program it doesn't know instead of
  guessing from its name.
- **Models no longer think at full strength about small questions.** Muse Glimmer 1.5 thinks as hard as
  it can unless it is told otherwise, and nobody told it. With Ollama it now follows the effort you
  chose, and Medium is what its makers call medium.
- **The temperature is automatic.** Every model got 0.4, whatever its makers recommend. Now each gets
  its own, and 0.6 where Ollama knows none. A number you choose goes before it, and Settings > Tuning
  has "Back to automatic". If you had chosen exactly 0.4 yourself, choose it once more.
- In a narrow window "Ollama isn't answering" no longer cuts off the model's name.
- **Long chats keep more of what was said:** they are summarized when the context is 75% full, no longer
  at 60%. Cloud models still get 150,000 tokens at most.

## 0.7.1.2 — 2026-12-31

- **You can always get back to a regenerated reply.** When the first reply was stopped or failed before
  its first word, going back to it (1/2) left no arrows to return to the new one. They now stand under
  the line that says how it ended.
- **Fewer chats keep your first message as their title.** One unusable answer from the model, a
  stopped first reply or closing the app was enough for a chat to stay without a name. Now it gets
  one after a later reply, and so does an older chat you go on with. A copy of your message no longer
  counts as a name, and a three-word message like "write a poem" is named after its reply.
- **Marlin 9B names its chats.** It writes a short answer into its thoughts and stops there, and
  Cagentic took that for no answer.
- **Muse Glimmer 1.5 names a chat before its first reply in Ollama.** It thought about the name at
  full strength first, so the name came after the reply.
- **"Thinking off" is heeded by more models:** Marlin 9B no longer thinks then, and Muse Glimmer 1.5,
  which can't stop thinking, keeps it as short as it can.
- **The Reload button stays after Cagentic was restarted.** Sending the first message of a new chat
  took it away, and nothing said any more why the message didn't go out.
- **Settings > Tuning shows the context length your model really has.** With a model that runs with
  Magnitude, LM Studio or a cloud service it showed the number saved for Ollama, so it could say 64K
  while the chat said 128K.
- **The context length of a model that runs with Magnitude can be changed** in Settings > Tuning. It
  goes for that model alone, and the slider has the sizes Magnitude offers for it on your computer.
- On a Mac, the button for the sidebar can no longer end up under the window's own three buttons after
  a change of the page's size.

## 0.7.1.1 — 2026-12-31

- **The Mac window has no grey bar above it any more.** The red, yellow and green buttons sit in the
  sidebar's top row, with the button that hides the sidebar beside them. An empty part of that row
  moves the window, and a double click there does what System Settings says.
- **Magnitude's own versions of models are easy to find, and say why you would take them.** A search
  for a model now includes the version made by Magnitude's own team (`magnitudedev`), its page says
  what is better about it on your computer, and the page of every other upload points to it.
- **Magnitude's small files (EQ1 to EQ8) can be downloaded and used.** They were offered with Ollama,
  which can't open them. They need Magnitude 0.3.60; Cagentic asks before it updates an older one.
- **Cards from more models are drawn.** Muse Glimmer marks them as `json`, and they stood there as code.
- **Chats get a real name with slow models too, and with ones that always think.** A model that needed
  more than five seconds for the name was never asked again, and one that can't stop thinking ran out
  of room before the name, so their chats were called what you had typed. Now they are named right
  after the reply, without keeping you waiting.
- **"Too big for this computer" is no longer said of Magnitude's models because of a long context
  length** in Settings. That setting is Ollama's. The label now says so when it is the context
  length, and not the model, that doesn't fit.
- **Chats that 0.7.0 had shortened are whole again** when you open them.
- **An Ollama that freezes during a reply is given up on after about four minutes,** where it was half
  an hour, and a cloud service that goes silent in the middle says so.
- **Approving a click, a text or a script in the browser shows which page it is on.**
- **Two models chosen for two chats that are still opening** both count.
- "Get one that can", for pictures, lists the models that see them, and more of those are marked in
  the search on Hugging Face.
- A project that is deleted right after it was renamed stays deleted.
- A reminder for today's date that names last year is no longer kept in the past.
- A server that only speaks http isn't called a certificate problem any more, and a picture that is
  too large for the terminal says what the limit is.
- After an update, Cagentic says once that "Act without asking" now ends when you quit, and that an
  older version is still running, if one is.

## 0.7.1 — 2026-12-31

### Replies and chats you can rely on

- **Thinking no longer turns up in the answer.** When a model mentioned a think tag in its own
  thoughts, Cagentic took them for finished, and the rest of them appeared as the reply, down to a
  stray `</think>`. Thinking now travels apart from the answer all the way, also in saved chats.
- **With thinking switched off, a model doesn't think.** Some from Hugging Face, Qwen3 and Gemma 4
  for two, did anyway, and their thoughts stood there as the answer until they were done. Now they
  answer right away, and their chats get a name. Tuning says when a model always thinks, or never
  does.
- **Stop works at once,** also while a model loads, a command runs or a page is being fetched, and
  what was written so far is kept. On Windows it waited until the model had finished.
- **Every request to a local model starts about two seconds sooner on Windows,** where looking for
  `localhost` took that long each time.
- **An error is one plain sentence and stays with the chat.** A model without tool support can
  answer, and an example in JSON no longer runs as a tool.
- **A reply goes on without you.** Open another chat and ask something there, reload the page or
  close the window: the reply is written to its end, and is all there when you come back, with what
  it wants to ask you. The sidebar shows where one is being written, where one waits for you and
  where a new one is. All of these used to end it. Quitting asks first.
- **A second window catches up when you turn to it,** Chrome's side panel beside the app for
  instance. It joins the reply that is being written, and shows what was changed in the first one.
- **The first message is never lost,** not even when Cagentic is closed during the reply. An app
  window, a terminal and a phone can use one chat: before, the last one to save won.
- **A chat looks the same when you open it again.** Steps, times, cards, answered buttons and what was
  said on the way stay as they were, in the same order.
- **A reply goes on after the laptop was closed,** and so do a command and a tool that were at work.
  Hours of sleep counted as silence, so the reply ended half a second after you opened the lid.
- **After a crash or a power cut the chat says so,** with Continue for a job that had begun and Try
  again for a question. The question stood there with nothing under it.
- **When a reply took longer than half a minute and you are somewhere else, a notification says that
  it is done,** and a click on it opens the chat.
- **Every version of a reply and of a question stays.** "2/3" with two arrows under it leafs through
  them, each with all that came after it, also when the chat is opened again. Editing an earlier
  message removed everything below it for good.
- Edit and Regenerate hit the right message, also in a long chat.
- Opening a chat doesn't move it to the top, and chats are named after what they are about.
- **Word, Excel, PowerPoint and PDF files can be read.** A file that can't be is refused with the
  reason, and Turkish and other letters in names and texts arrive as they are. A PDF from a bank,
  which may be opened but not changed, can be read too, and a damaged file is called damaged.
- **A photo from a phone goes along, whatever its size.** One above 8 MB was refused.
- **Cagentic stays quick however much is in it.** With many pictures in the chats the window opens in
  0.4 seconds instead of 2.5. With 3,000 chats the page stood still for half a second after every
  reply, and deleting a chat took more than a second.
- **Ctrl+P prints the whole chat,** black on white. It was one page, cut off, with the message box on it.
- Arabic, Hebrew and Persian read from right to left, and formulas such as binomials and remainders
  are shown as formulas.
- **A long chat stays readable after it was condensed** for the model, and room is made before every
  request. Ollama used to cut off the start of the chat without a word.
- **Commands that hang are ended, with everything they started,** and what they had printed is kept.
  "Always allow" covers that one command, and edits keep a file's encoding.

### Using a model makes sense

- **You can see what the model is doing.** A reply that waits for the model to be read from the
  disk says "Loading Qwen4 35B A3B into memory" with how long that usually takes, then "Reading
  your message", and "Thinking" only when it thinks.
- **Also while it writes a file.** That takes a minute or more, nothing can be shown before the file
  is complete, and until then there was one sentence with a dot behind it, or "Thinking 12s" that
  stood still. Now the line says "Writing a file tea.html" and counts on.
- **A reply that ends because the context is full says so,** and where to raise it. "Longest reply",
  which had nothing to do with it, was what it named.
- **A model that can't find its end is stopped.** When a reply fills the context, Ollama lets the
  model forget the question and write on, so "Hello, Hello, Hello" went on for ever. A reply ends now
  when it is as long as the whole context.
- **A chat is no longer called "Title: Binary search".** Small models put that in front of the name
  they are asked for.
- **Tuning no longer warns about the model we recommend.** A mixture of experts is made to run with a
  part of it on the processor. It said "Runs well" in one place, and "that makes it slower", in
  orange, in the other.
- **Tools work with models that write the call into their text.** Qwen, Llama, GLM, Gemma, Mistral,
  Granite and others each do it in their own way, and "<function=read_file>" stood there as the
  answer while nothing happened. Thoughts between marks of their own stay out of the answer, too.
- **A chat says so before it leaves this computer.** After a change from a local to a cloud model, a
  line above the message box says that the next message takes the whole chat along, with the way back.
- **A model that thinks in circles is stopped** and asked for its answer, without more thoughts. A
  small one went through the same paragraph thirty times in six minutes, and would have gone on until
  its context was full. All there was to see was "Thinking".
- **The dot beside the model is about the model:** green when it is in memory, hollow when it
  isn't, red when it is gone or its engine is off. It used to be green in all three cases.
- **One readable name everywhere.** "Qwen4 35B A3B", not "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-
  Q4_K_M" on one screen and "Qwen4-35B-A3B" on another. The exact tag is in the tooltip. Who packed
  it ("bartowski") is only said where two would read the same.
- **The speed under a reply is the model's.** It divided by loading and reading too, so a model
  that writes 28 tokens a second showed 3. The line also names the model that wrote the reply, and
  it is still there when a chat is opened again.
- "Local gateway ready" is gone from the corner. It speaks up only when something is wrong.
- **Choosing a model loads it.** One click selects it and puts it into memory, and choosing another
  stops the first. It took Use and then Load before. A model also starts loading while you type
  your first words, so less of the wait is left when you send.
- **The first word comes sooner.** Before a model answers it reads its instructions and the chat, and
  it only began when you sent. Now it reads while you type. With a small model on a processor and
  all the usual tools on, that was most of a minute.
- **There is less to read, too.** Tools with nothing to work on aren't described to the model: Git
  outside a repository, MCP without a server, PowerShell where there is none. That is a fifth of
  what a new chat began with, and they are back as soon as there is something for them.
- **A clearer model menu:** the whole name on its own line, then the size and whether it runs well on
  this computer, the model in use on top, and Load only where it means something. If Ollama is off
  there is a button to start it, and a name you don't have leads to its download.
- Ctrl+Shift+M (Cmd on a Mac), "Switch model" in the Ctrl+K window and `/model` open the menu.
- **A reply that failed has buttons for what it advises:** start Ollama, try another model with the
  same question, download the missing model, lower the context length, change the key, continue, or
  try again. It ended with a sentence about where to go in Settings, and the message had to be sent
  once more by hand.
- **A picture for a model that can't see pictures says so before you send it**, with a button to the
  models that can. If it was sent already, the same button asks your question again there. The model
  menu and the Models window name the ones that see pictures.
- Ollama's cloud models have their own heading in the menu. They stood under "On this computer".
- Buttons and states use the same words: Load and "Loaded", Unload and "Unloading…". It said "In
  memory" and "Freeing its memory…".
- **A message goes to the model you have just chosen,** however fast you type. It could still go to the
  one before. If the chosen model can't be had, the message comes back to the box and goes to nobody.
- **A model you choose stays with the chat you chose it in,** also when you open another chat right
  away or have two windows. One model could be shown while another one answered.
- **A second chat waits for the first one's answer** when there is no room for both models, and says
  so. It pushed the first one's model out of memory in the middle of a reply. The same goes for an
  answer that another program, such as `ollama run`, is getting.
- **The top of the window follows the model during a chat too.** It says at once when Ollama stops, and
  "Waiting for Ollama to answer" with what helps when it hangs. It went on saying "Loading".
- **A model that can't be loaded comes with the step that helps:** a lower context length, room in
  memory, starting the engine, a fresh download of a file that is damaged, or installing Ollama again
  when the part of it that runs models is gone.
- **The buttons under a failed reply go by what you have done since.** Once you chose another model,
  wherever, the first one is "Try again with" its name. For a model that doesn't fit, another model
  comes before the settings. A first message that is too long isn't sent into a new chat any more,
  where it was too long again.
- It is said once, in the chat, and not in a notice on top.
- **While a model loads, one line stays,** with what holds it up below it. It jumped between
  "Loading", "Starting Magnitude" and "Making room in memory", and counted the wait as loading.
- **Two big models no longer load at the same time,** one in Ollama and one in Magnitude, on a
  computer that has room for one. The second says what it waits for, and a model that another program
  pushed out is loaded again.
- **Cancel and Unload always end it.** Pressed twice, or just as the model had loaded, they left the
  chat waiting for ever.
- **Quitting frees the models that only Cagentic used.** One that another program is using stays, and
  so does one that is to stay "Until Ollama quits". Closing the terminal took the app's model away.
- **New chats start with the model you chose last.** Opening an old chat no longer changes that, and
  "Default model" in Settings no longer switches a chat that has begun.
- "About 40 s" beside a loading model is learned only from loads that were finished.
- What you change in Tuning during a reply counts from its end, and Tuning says so. A new context
  length made Ollama load the model again in the middle of the answer.
- A model that is here under two names is loaded under both, and deleting one of them says that this
  frees no space.
- The arrow keys, Page Up and Down, Home and End work in the model menu and under Installed, and long
  lists follow your typing two to three times faster.
- A longer context length is only advised for models that can have one.
- **What didn't work is said in one way:** "Couldn't delete the chat. Another program is using its
  file. Try again in a moment." Some of these sentences were about a gateway or an event stream.

### ChatGPT and Claude models

- **Current OpenAI models answer again,** use tools and show their thinking. Every one since GPT-5.6
  failed on the first message.
- **Claude shows its thinking,** and goes on with it after every step. The settings for thinking and
  effort reach the models of both services.
- **They get the pictures you send.** Both were asked without them, and nothing said so.
- **What went wrong is one sentence with what helps:** no credit left, a key that isn't accepted, a
  school or office that looks into secure connections. It was the line of a web library.
- **A limit per minute is waited out,** with a countdown and a working Stop, and a connection that was
  gone for a moment is made again. Both ended the reply, also at step 20 of a job.
- A chat goes on when you change from one company's model to another's, and after a reply that a
  safety check stopped. Every later message was refused.
- **The price under a reply is all of it,** with its helpers and the name of the chat. Long jobs with
  GPT-6.2 and later cost about a third less, because what was sent before is paid once.
- **A pasted key goes to the service it is from.** One from OpenRouter or Groq was sent to OpenAI,
  which refused it.
- LM Studio loads a model with room for 4,096 tokens until somebody changes that. Cagentic notices and
  says so. After the first message the model had no tools any more, without a word.
- DeepSeek, Kimi, Gemini and Mistral models can finish a job with tools. They ended at the second step.

### One look

- **Menus, dialogs and buttons are drawn once.** The "⋮" menus, the model menu and the list behind
  "/" were four designs, and buttons came in three sizes. Dialogs open and close without a flash.
  After Esc no thick ring stays around the button you had clicked.
- **The title of a chat makes room for the model's name.** With a long name the two were written on
  top of each other.
- **Notices stand in the top line** of the chat or the dialog. "Saved" and the rest came up over your
  question, or across the line under a dialog's title. "Gemma 3 12B is ready" appears only after a
  wait of ten seconds or more, and not while you write or a reply is coming.
- The search window (Ctrl+K) leaves the chat behind it readable.
- **The app works as narrow as Chrome's side panel.** Names of models have room there, and why a step
  didn't work can be read to the end.
- A notice stays as long as it takes to read and while the pointer is on it, and a click puts it
  away. It stands over what it is about.

### When a model uses tools

- **Models that can't call tools by themselves can use them now.** Gemma 3, Phi 4 and many from
  Hugging Face were never told how. Asked to read a file they made up what was in it, and asked for
  a reminder they said "I'll set it" and set none. They are shown how to write a call, one that is
  nearly right is understood, and nothing they make up behind it is shown. The same goes for SmolLM3
  and the small DeepSeek R1, which are listed as able to use tools and never got to see one.
- A call that Llama 3 writes behind a sentence is made. It stood there as code, and nothing happened.
- A model asked to read a file "to the end" gets it. It asked for the lines up to "inf", and got an
  error.
- **A reply says what it did,** "Read 2 files, ran a command", and what it is doing, "Running a
  command…". It said "Used 3 tools", and you had to open that to learn which.
- **A step says what it was about and what came of it, once:** "Read notes.md · 5 lines", "Couldn't
  read plan.md · It isn't there". A command that ended in an error no longer gets a tick, and a
  step you said no to isn't told as if it had happened.
- Why a step didn't work can be read to its last word. It ended in "…" with half of the window empty.
- **Every step opens to what came of it:** what a command printed, the lines that changed in a file,
  what was found, the text of a page. All you could see before was one line, cut off.
- **A file the model wrote stands at the end of the reply,** with Open and Show in folder. Open is
  there for documents, pictures and web pages, never for something that would run.
- **What the model did to a file can be undone,** with one click in its step, until you quit Cagentic.
- **An edit that is nearly right is made.** With one space too many in the text to replace, a small
  model got "Couldn't edit" and tried again and again. Where only one place can be meant, it is done.
- **Approving a change shows the text that changes,** not a patch's technical lines, and "Always
  allow" says what it covers: "Always allow writing any file".
- The time under a reply leaves out the minutes it waited for your answer.
- **An approval can no longer be given by accident.** The card took the cursor, so the first space
  of what you were typing pressed Approve. Now the cursor stays where it is, and for its first
  moment the card takes no answer: not from a second click, a key that is held down or half a word.
- **It asks a question you can say yes to:** "Run this command?", "Save this file?" with the name
  and the folder it goes to, and in one sentence what the command can reach.
- With an empty message box, Enter approves and Esc says no. Esc used to end the whole reply on a
  card that said "Deny Esc".
- "Allow … until I quit" stands apart from Approve. What you allowed stays in the chat until your
  next message, with Undo. It used to be on screen for a blink.
- A plan you approved, or didn't, stays in the chat, also after you open it again.
- A question from the model takes an answer in your own words first, and has a Skip button. Once
  answered it stands in the chat once.

### Helpers and work in the background

- **What was done in the background is there when it is done.** The answer comes into its chat by
  itself, and the bell leads to it when that chat isn't open. It waited for your next message, and was
  lost when Cagentic was closed before that.
- **You see what a helper is at,** "Asking a helper · Read notes.txt, 3 lines", and above the message
  box what still runs in the background, with Stop.
- **A helper says what it really did.** One that failed, or wasn't allowed to save its file, was shown
  as done, and the model reported success.
- A helper can do no more than its chat may do without asking, so sending one is no question any more.
  It had the web where you had switched it off.
- With a local model a helper begins to work much sooner, in our test after 7 seconds instead of 86.
- Quitting asks when something still runs, an update waits for it, and after a power cut the chat says
  what was cut off.
- Commands find programs that you installed while Cagentic was open.

### Git, GitHub and hooks

- **A commit shows which files go into it before you say yes,** and Stop ends the checks it waits for.
  It refuses a file that still has the marks of a conflict in it.
- Looking at a change or at the history starts no program that the folder itself names, and never waits
  for a passphrase that nobody can type.
- "What did I do in the last commit?" gets an answer, and a comment or an issue that can't be made says
  why before you are asked for your yes.
- **A hook copied from Claude Code works,** and one that is missing or broken says that nothing was
  checked. Both were passed over in silence.

### Reminders, calendar and routines

- **"Tomorrow at 9am" is understood,** and so are "friday 14:00", "in half an hour", "2 January at
  noon", "morgen um 9", "yarın 9'da" and many more. Only "tomorrow" alone was. Anything else was saved
  without its time, so it never rang, and nothing told you.
- A time that can't be read, or that is over, is no longer saved at all: the model hears why and
  tries again, and the step says "Set a reminder call mum · tomorrow at 9:00".
- **A reminder rings once, on time and with its own words.** The notification said "1 overdue
  deadline", a meeting was announced every minute for an hour, and everything open came again at
  midnight. One you leave open comes back once a day in the morning.
- **A bell in the header shows what is due,** with Done, In 1 hour, Tomorrow and Hide. A notification
  comes from Cagentic, and a click on it opens the bell. It came from "PowerShell" and did nothing.
- Reminders work in a new installation. They were switched off, and the model said "I'll remind you"
  all the same.
- Calendar events take the same times, and an end like "16:00" or "2 hours", and "Thursday 14:00-15:00"
  is a start and an end.
- **"What was on last month?" shows last month.** It listed the month to come, and so did "this week".
- "Make it 10:00" keeps the day a reminder is for. One for Friday moved to tonight.
- A goal, an event or a reminder that is there already isn't made a second time, and "delete all" no
  longer deletes the one with "all" in its name.
- You aren't asked to allow what can't be done, and the question shows what will be saved.
- **"Is it too late to call?" gets an answer.** The model knew the day but not the hour, and guessed.
- One notice that couldn't be read emptied the whole bell, and nothing after it rang.
- **Routines run at their time and say how it went.** One made at 10 for 8 o'clock ran at once, a
  failed one said "Your day is on track", and a chat had to wait for them. Now a routine waits until
  you are done, its results have a chat of their own, and one that needs the web can have it.
- Settings > Notifications lists your reminders and routines, with Run now, Stop and Delete.

### What Cagentic remembers

- **Learning from your chats no longer holds you up.** After every fourth message or so the next one
  waited, 14 seconds in our test, because the model was busy learning. It learns when you have been
  away for 20 minutes, only from what you typed yourself, and stops the moment you are back.
- **What it remembered is a line in the reply, with Undo.** The same goes for a skill it wrote.
- Memory works in every language, and "forget that" takes only what you meant.
- Skills are used without a question, and only in the chat that needs them.
- Notes keep their titles: two with the same name, or with a name in Russian or Japanese, replaced
  each other. The project commands and the CLAUDE.md of a folder work in the app as well.

### The web and your browser

- **The model reads the article, not the page's source.** On 61 of 82 news pages we tried it got
  nothing of the article and made its summary up. Long pages are read in parts, PDF and Office files
  too, and a page that is blocked or gone is called that.
- Code on a page comes whole. On nodejs.org and others the names in it were missing, and the model
  read `const {  } = ('node:http');`.
- **Search leaves out the ads and says so when it is blocked.** Without internet both ask whether
  this computer is online, and Stop ends them at once.
- **Numbers like [1] in an answer lead to their source.**
- **Connecting Chrome takes three steps and no key to paste.** Settings and `/browser` show them, the
  extension comes with the app, and it finds Cagentic by itself, also beside an open terminal. Its
  side panel shows your chat and can add the page you are looking at to your message. If you had the
  extension before, remove it once and add it again.
- A link to a file on this computer, dropped into a message, tells the model which file it is.

### MCP servers, calendars and mail

- **The setup block on an MCP server's page works as you copied it.** Paste it under Settings > Tools >
  MCP servers, which also says how each server is doing. Such a block was passed over without a word,
  and a quotation mark that was missing in it kept Cagentic from opening.
- **A server may take its time to start, and when it can't you read why:** "npx isn't installed on this
  computer. It comes with Node.js". After ten seconds it was "timeout waiting for 'initialize'".
- The question before a connected tool is used names the tool, its server and each value it is given.
- "claude mcp add …", "codex mcp add …" and "npx …", which most pages show first, can be pasted there
  too.
- **Calendars and mailboxes are connected in Settings,** and the assistant knows which ones are.
- **Connecting a calendar or a mailbox says whether it worked.** It is read at once, and what is wrong
  comes with what helps, such as the app password that Google, Apple and Yahoo ask for. A wrong
  password was "OK", and nothing ever arrived.
- **Your mail password only goes to a server that proves who it is.** Anybody on the same network could
  have asked for it.
- **A calendar shows what repeats,** and what was moved or called off, at the hour it has where it was
  written. A weekly meeting was there once, on its first day.
- What you change or delete on your phone in a connected calendar stays that way. Cagentic undid it.
- A mail you have read on the phone is no longer new here.
- **The model can't read your keys out of the settings any more.** It could ask for some of them
  without a question, and a cloud model then had them.

### Charts and cards

- **A chart, a table or another card stands in the reply, where the model made it.** It opened in a
  panel that pushed the chat aside, and with the panel closed there was a button "1 outputs". Charts
  are black, white and grey like the rest, and a long table scrolls in its place.
- **Charts show what the model wrote and nothing it didn't.** Data in any of the usual shapes is
  read, "n/a" is a gap and not a number, and bars below zero are there. Weather, shares, sports and
  calendar cards no longer fill in things nobody said.
- Text in charts is as large as the text around it, and a Copy button takes tables to a spreadsheet.
- A form can't be sent empty, and a list keeps its ticks.

### The window, the tray and updates

- **The window opens where and how it was,** on a screen that is there. A right click has a menu with
  Paste and spelling, Ctrl and +, - or 0 change the size of the text, and nothing leads back to the
  start screen.
- **The tray icon is there after signing in,** sharp, and never in the way of a shutdown.
- Start when I sign in agrees with the switch in Windows' Task Manager, and works on an account where
  nothing has started by itself before. There it did nothing.
- **An update can be cancelled and tried again,** keeps your choices, and is not blocked by an app in
  the tray. Uninstalling closes the app first.
- **An update says what it waits for,** and can go ahead when that is only a server in the background,
  which never ends by itself. Settings says why a check for updates failed.
- A PC without WebView2 gets a sentence and a link instead of a white window, and the version from the
  zip starts.
- On Linux, updates, quitting and Settings work in the app's window.
- Your computer doesn't go to sleep in the middle of a reply or a download.

### On Windows

- **Commands arrive as they were written.** Git Bash took one of two backslashes away, and Stop didn't
  reach what it had started.
- **"Put it on my desktop" finds your desktop,** also when OneDrive has it. A second folder called
  Desktop was made. Searching for a word no longer downloads your whole OneDrive.
- **A program with a window stays open.** Notepad was closed after two minutes, with all you had typed.
- **A table for Excel opens with its letters and in columns,** in countries with a comma in their
  numbers too, and a script for PowerShell keeps its letters.
- Lists from PowerShell come whole. Paths ended in "…".
- A file that OneDrive or a virus scanner holds for a moment is waited for.
- **Nothing that lies in your project's folder is started unasked.** Windows looks there first, so a
  project with an `npx.cmd` or an `ollama.exe` of its own could have had it run.
- "Open" asks which program to use for a file that has none yet, and when voice input can't work it
  says that Windows key and H dictates.
- After a flight, "at 15:00" means the clock of the place you are in.

### On a Mac

- **The window has the usual menus:** Undo and Redo, Minimize, a right click with Paste and spelling,
  and Cmd with + and - for the size. Tab reaches every button.
- **Messages come from Cagentic,** and a click on one opens its chat. They came from "Script Editor".
- **The app works on macOS 11 to 13.2.** The window opened there, and nothing in it did anything.
- Shortcuts leave your Mac's own ones alone, and it stays awake during a reply or a download.

### Your data

- **A damaged database repairs itself** from the newest good backup, what can still be read and the
  chat files, and the page says what happened. Before, the app no longer opened.
- **A full or write-protected disk doesn't keep the app from opening.** It says that nothing can be
  saved. The same goes for a settings file that can't be read, which used to reset every setting.
- A chat keeps the folder it works in, and opens when that folder is gone.
- Theme, text size and voice stay when the port changes. When its port is taken, the app starts on
  another one and says so.
- After the update Tuning no longer shows a context length of 32768 as your own choice.
- "Export everything" has your skills in it as well, and leaves out every key, also those inside
  addresses and command lines.
- The daily copies take 1 GB at most. With many photos in the chats they had several.
- No website can find out that Cagentic runs here, or try pairing codes.

### The terminal

- **Closing it ends it.** A closed window left Cagentic running, on Windows with a full processor
  core and the model in memory. `cagentic < file` and `echo hi | cagentic` answer and end.
- **"/" and "@" open their menus while you type.** Words wrap at the edge of the window, tables have
  columns, and the text is readable on a light background.
- **A chat goes on where it was:** `--continue` and `/resume` go back to its folder and its model and
  show it as it looked live. A window closed in the middle of an answer loses nothing.
- **Messages typed during a reply wait their turn,** each as its own message, and a pasted text stays
  one. The up arrow takes the last one back.
- A command shows what it printed, Ctrl-O shows all of it, and an approval is a question with one line
  of choices. "Not sandboxed" is said once, not under every command.
- `cagentic -p "…" > file` writes the answer and nothing else.
- `--format json` and `--format stream-json` say what to type when a model fails, and a failure always
  has an `error`.
- **`git diff | cagentic -p "Write a commit message"` reads what is piped into it,** and says how much
  came. It answered without, and said nothing about it.
- **Charts are drawn in the terminal too,** as a table with bars. One from a chat of the app stood there
  as the code it is written in.
- **An open terminal follows what you change in the app, and the app what you change there.** With
  "Learn from chats" switched off in the app, a terminal that was open went on learning.
- `/rewind`, `/delete` and `/resume` mean the chat you see, and deleting asks first. `/retry` keeps the
  reply that was there.
- **`/todo` shows your list,** and what runs in the background and what a team has found out come into
  the chat, as in the app.
- **`/load` and `/unload` are there,** and a message says that its model is being loaded, how big it is,
  and that Ctrl-C stops it.
- **`/pull` says before the download** that a model can't chat or that your Ollama can't run it, and
  shows what a name could have been that doesn't exist.
- `/pull` and `/model` with words search Hugging Face, and say in the list what this Ollama can't run and
  what runs slowly. `/pull gemma3` takes a size as the answer to its question.
- What didn't work says what to type. It named pages of the app's settings.
- `/set model`, `/set host` and `cagentic --setup` look at the model before they save it, and
  `cagentic --doctor` checks the one you chose.
- **`/model` alone lists the models and asks which,** as the first start does. Enter keeps the one in
  use. It took `/models` and then `/model 2`.
- The line at the bottom names the folder again in a window of usual width, where only "…" was left
  of it, and `/undo` says "notes.md is as it was" instead of "reverted edit on" and the whole path.

### Reading a reply

- **The chat keeps still while you read.** Your question goes to the top when you send it, and the
  reply fills the window under it without moving. Once it is longer than that the end stays in view,
  until you scroll up or select something. "Latest" brings you back.
- **One line at the end says what is going on:** loading, reading, thinking, or the command it is
  running and for how long. There were three such lines in three places, and the text went up and
  down with every step.
- What a model did stands where it did it. All of it was above the first word of the reply.
- **What a model thinks is as readable as its answer.** Most think in lists and headings now, and
  all of it stood there as "1.  **Analyze the Request:**", with its marks. A helper's answer, a web
  page and a note open under their step the same way.
- A reply that you stop in the middle of a bold word stays bold there. It turned into "**Day 2: Bel".
- **Replies are easier to read:** even distances, lists with air between the points, headings that
  can be told apart, numbers that line up in tables, and no jump when the reply is done.
- The Copy button of long code stays in view, and a long web address no longer runs out of the
  column.
- **A copied reply keeps its formatting.** A table arrives in Word, a mail or Notion as a table, not
  as bars and dashes, and what you copy with the mouse no longer brings the app's colors along.
- **Files and pictures you sent can be opened again** with a click, a picture in the full window.
- H<sub>2</sub>O, x<sup>2</sup> and <kbd>Ctrl</kbd> are shown as meant when a model writes them in
  HTML. The tags stood in the text.
- **In code, words like `def` and `return` stand out,** and so do numbers like `0x8769`. They looked
  like everything else, and names of functions were gray. Output without a language has no empty bar
  over it any more, and ticked lists have the app's own boxes.
- "This reply was stopped" stands under the last words, not under Copy and Regenerate. If it had only
  been thinking, there is "Try again".
- In a chat of more than 320 messages, sending one made the page go far back and race down again.
  What went from the top is behind "Show earlier messages", and is found by Ctrl F as well.

### Without a model yet

- **The first screen gets you a model.** It shows the one that suits this computer with a Download
  button, a smaller one to start with if that is a big download, and how far it is. It used to lead
  to a window with four tabs.
- **Write your first message while the model downloads.** It waits and is sent when the model is
  ready, and the model is chosen by itself. The top of the window names it and says how far it is,
  instead of "Choose a model". A message written before there is any model waits in the same place;
  Enter seemed to do nothing.
- **"Use ChatGPT or Claude instead" opens the place where the key goes.** It opened a page that asked
  for Ollama again. After the key you choose a model, with the newest first, and Ollama is not
  asked for any more.
- The start screen offers what helps: getting Ollama when it isn't there, and trying again when it is
  installed or on another computer but doesn't answer. It offered the download for all three.
- **An Ollama you install while Cagentic is open is found and started.** Cagentic went on saying that it
  was missing. On a Mac it says that Ollama is waiting for your password, and an Ollama from
  Homebrew is found.
- The first screen shows every model that is on its way, and keeps a smaller one on offer while a big
  one downloads.

### Finding and downloading models

- **The Models window is rebuilt around one question: what should I download?** An opened model
  shows the size that suits this computer with one clear Download button. The other sizes are
  folded under it, instead of 23 names like Q5_K_S with the worst one first.
- **A download says how far it is, how fast, and how much longer it takes.** The sidebar and the
  model menu show the percentage while the window is closed.
- **When it is done, one button starts using it,** also from the message that says so. A download
  you stop is gone from the list at once, and past one gigabyte Cancel asks first.
- Installed is a plain list: name, size, and Use. Loading, deleting, the model's page and its
  exact name are behind "⋮". It can be sorted by age, size or name. The space models take up is said
  without the cloud models, which take none.
- "Models up to about 9.4 GB run well here, some kinds up to 55 GB" says in one line what this
  computer is good for.
- Each tab comes back as you left it, with your search and the model you had open.
- Installed no longer turns into a list of search results when a slow search is answered after you
  have gone there.
- Searching Hugging Face for "qwen3 8b" puts Qwen3 8B first, not whatever is trending.
- **The Ollama library answers what you typed.** "gpt-oss 120b" opens that size, a model that isn't in
  its list is said to be missing and can be had by its exact name, and only a slip is taken for one.
  What this computer can run comes first, and where Ollama's own file is slow here, the library
  offers the one that runs well.
- **What you have is marked in both searches,** whichever of them it came from, and its page begins
  with your copy. What you typed in one search comes along to the other.
- **24 more kinds of mixture-of-experts models are recognised.** They said "Runs slowly" on a computer
  that runs them well. What does run slowly is no longer recommended, and says why it is slow.
- "Download Kimi K3 anyway?" says how big it is and what this computer has.
- The size of a model that sees pictures is what will be downloaded. It could be a third more.
- A name that isn't in Ollama's list leads to Hugging Face, and an empty list to what runs well here.
- On a small window an opened model takes the place of the list, and Esc goes back to it.
- **"Runs well", "Too big" and "Can't run yet" stand in the list,** before you open a model, also where
  its name says nothing about its size. A size you can't use is no longer the one suggested.
- Uploads that aren't a model by themselves, such as one cut into layers for another program, are no
  longer offered.
- **When Hugging Face is slow or limits how often you may ask, the window says so.** A search asked
  again with every letter, and held up everything else, a message too.
- The time left of a download no longer jumps about, "Try now" works while nothing is coming in, and
  suggested models no longer promise a speed your computer doesn't reach.
- **Cancel removes the half model wherever your models are,** on another drive as well. Where Cagentic
  can't reach the files, with Ollama in Docker or on another computer, it no longer says that nothing
  was kept.
- Cancel no longer deletes a model that a terminal had downloaded at the same time. A big download that
  was cut off by a crash doesn't start again behind your back.
- A model that is only being tried out after its download can be used, and isn't shown as downloading.
- The button in the sidebar says "Checking" and "Downloaded" instead of "100%" and "Ready".
- Names are understood as they are copied: with a full stop, or from a command in a Windows window.

### Writing messages

- **Several messages can wait for a reply**, each with Edit and Don't send. The second used to
  replace the first without a word. They can have files too.
- **Send stays available while a reply is written:** it appears beside Stop as soon as you type, in
  its usual place. Stop stood there, so a click on Send ended the reply.
- Stop puts a waiting message back into the box, and leaving the chat keeps it as a draft.
- The message box grows to two fifths of the window, and a long message you sent folds. **Several
  lines have the whole width of the box,** with the buttons under them.
- Opening a chat puts the cursor in the message box. Esc in the two "⋮" menus closes the menu
  without also stopping the reply. Enter waits for a file that is still uploading.
- **What you copy in Excel or Word is pasted as text.** Both put a picture of it beside the words, and
  the picture was attached.
- A microphone that isn't allowed says where to allow it, instead of "Microphone access was denied."
- Shortcuts work with Caps Lock on. Ctrl+Shift+M listened to the microphone instead of opening the
  model menu.
- The first screen suggests things anybody would ask.
- "Older messages condensed" no longer appears in new chats where nothing was condensed.
- The sidebar has one left edge, and the first line of code blocks is no longer indented.
- The chat and the message box share their edges, with less empty space before a reply. The box
  no longer moves up when the first reply ends.
- The context meter is a small bar until half of the window is used. "Context 23%" after one short
  question read like a warning, and a ring looked like something was still loading.
- A message that Cagentic refused, because it had been restarted, is still there after Reload.
- **What you type lands in the message box**, wherever you clicked last. After a click on a reply or
  on an empty spot the letters went nowhere. Page Up, Page Down and Ctrl+Home and End move the chat.
- **Editing a message shows its files,** each with a way to leave it out. They went along unseen.
- Edit works on the question being answered: it stops the answer first. It told you to wait.
- "/" anywhere opens the list of commands.

### Finding a chat

- **One search instead of two.** "Search" in the sidebar and Ctrl K open the same window. It finds
  chats by name and by what was said in them, and shows when each was last used. The box in the
  sidebar and that window used to find different things.
- **It finds the rest of the app too:** projects, models, actions for the open chat, and every
  setting, also by other words for it ("font" finds Text size), and it opens right there. One slip
  in a word is forgiven, and what comes closest stands under "Close matches".
- **Ctrl F finds in the open chat.** It counts what it found, goes from one to the next with Enter
  or F3, opens a folded thought or step that holds a match, and gives the cursor back at the end.
- What was found in messages is added at the end, so nothing moves under the pointer, and Enter
  waits for it when nothing else matches.
- Letters typed right after Ctrl+K all arrive. The first ones could get lost, and Enter then opened
  something else. The same goes for the model menu.
- **A chat found by what was said opens at that place**, lit up for a moment, instead of at its end.
- **A row in the chat list opens wherever you click it.** Only the words reacted, with 11 pixels
  above and below them that lit up and did nothing.
- The search answers at once with hundreds of chats, and knows more words: "alarm", "microphone",
  "disk space".
- A chat's name keeps what belongs to it. "C# basics" stood there as "C basics".
- A project's chats are indented under it, with "New chat" one click away, and opening one from
  the search opens its project in the list.
- More chats fit in the list, above all in a small window, which had the tallest rows.
- **A chat or project is renamed right where its name stands,** with a double click, F2, or a click
  on the title at the top. It took a window over the whole app.
- A new project says what a project is for.
- Shortcuts are written one way everywhere, "Ctrl Shift O", and "⌘ ⇧ O" on a Mac.
- Weekdays and months are in English like the rest of the app, also on a German or Turkish computer.

### Projects

- **A project's settings save themselves while you write.** Esc, Cancel and the x closed the window
  and threw the text away. The project's name is changed in the same place.
- **A new chat in a project says so:** "New chat in House move", and whether the project has
  instructions that apply. It looked like any other new chat. The header of a project's chat names
  the project, and a click on it opens its settings.
- **The sidebar stays as you left it.** What you folded is remembered, and projects are ordered by
  their last message. They changed places when one was renamed, and not when it was used.
- A new chat in a project could vanish from the list, and a new name turn back into the old one,
  when an answer came in late.
- **No two projects have the same name.** The window says so and keeps what you typed. "Add to
  project" lists them in the order of the sidebar, and the arrow keys go through them.
- **Names in the sidebar have the whole row.** Room was kept for buttons that only show under the
  pointer. A name that is still cut off is shown whole when the pointer rests on it.
- In a long list of chats the month stays at the top while you scroll, and the open chat no longer
  looks the same as the one under the pointer.

### Settings

- **You choose the folder Cagentic works in,** under General, with Open and Change. It said to ask
  for another one in a chat.
- **"Act without asking" asks once, shows in the header while it is on, and ends when you quit
  Cagentic.** It was called "Auto-approve tool actions", stayed on for good after one click, and
  nothing outside Settings said so. The question says what it can reach on this computer.
- **Tools are named for what they do.** The parts that are only how Cagentic works are folded under
  More, and "27 tools" is gone.
- **A tool that needs something else says what.** Browser lists the three steps for Chrome and says
  when it is connected. GitHub takes an access token and says whose it is. Each could be switched
  on, said "Saved" and did nothing.
- **Deleting says exactly what goes and what stays.** "Erase all data" didn't mention projects,
  reminders and routines, and backups were kept for the last seven days you opened the app, which
  can be months. Now they go after 7 days, and a deleted chat is taken out of the file as well.
- Every change says "Saved". Appearance, the voice and the send key changed without a word. What you
  typed last is saved when the window closes, and the app follows what you change in a terminal.
- **Replies are read aloud in their own language,** by a voice of this computer. It was a British voice
  for everything, in Chrome often one that sends the text to Google.
- Switches and chosen rows can be seen in Windows' contrast themes, shortcuts work with every keyboard,
  and writing Japanese, Chinese or Korean no longer opens or sends things.
- About says how an update is going in a sentence. The version stood there twice.
- Notifications has a button that switches Reminders on when it is off, instead of a sentence about
  it. Devices is there when there is one.
- **Every section is in reach in a small window.** The list became a row that was cut off after
  "Tools", with nothing to show that there was more.
- Connecting OpenAI or Anthropic links to the page where you get a key and says that it is paid by
  use. A key that doesn't work says so under its field, and after a good one you choose a model.
- **Tuning starts with the four settings people come for:** context length, thinking, temperature
  and how long the model stays loaded. It says how the model runs now, and what your next message
  changes about that. The other 18 are under Advanced, which says how many of them
  you changed.
- Tuning has one "Reset this page" button, and names the model as the rest of the app does. A model
  that Magnitude runs is no longer called a cloud model there.
- Models says when Ollama isn't running, with a button to start it. It said "No models found".
- **Models of an Ollama on another computer stand under "On another computer",** and deleting one says
  where that is. If its certificate isn't trusted, Cagentic says that instead of "isn't installed".
- What you type while a key or an address is being checked stays, and so does the cursor.
- **An OpenAI or Anthropic key says what is known about it:** it works, it was refused, no credit is
  left, or the service can't be reached. Without internet a made-up key counted as connected, and a
  right one as copied wrong. Key and address are saved together, so a key can't go to the wrong company.
- LM Studio, OpenRouter and others that stand in OpenAI's place are called by their own name.
- **Tuning says when a context length needs more memory than this computer has,** before a load fails.
  Scrolling no longer changes the number you clicked last, and 0,7 is read as 0.7.

### One place for all local models

- **Models that run on Magnitude are no longer a separate section.** The Big models tab is gone.
  They are found, downloaded, loaded, chosen and deleted in the same lists, with the same buttons
  and the same download bar as every other local model, and share one group in the model menu.
- **Cagentic picks the engine.** Models Ollama runs well stay on Ollama; large mixture-of-experts
  models that don't fit the graphics card go to Magnitude. The first one asks before it installs
  Magnitude, then does that and the download in one go.
- For this PC suggests bigger models that should run on this computer, beside the usual ones.
- If Magnitude can't run a model but Ollama can, the download moves to Ollama by itself.
- A model that is in Ollama's folder is listed once, not once per engine.
- A model you have for both engines is called "(Ollama)" and "(Magnitude)", so you can tell which.
- **Load and Unload react at once for them too,** and say what a load waits for, how big the model is
  and how long it has been loading.
- **When such a model crashes, runs out of memory or is gone, the reply says so** in plain words, with a
  way out, and Magnitude comes back by itself. If it can't start, Cagentic says why, and the next
  download of a big model repairs it.
- **Magnitude ends a few minutes after its models are unloaded,** and starts again with your next
  message. It kept up to 900 MB of memory.
- If Magnitude can't be installed, the download says why: no internet, a full disk, or how to do it by
  hand.
- Pictures reach the models of Magnitude that can see them.

### Deleting models

- **A model you aren't using can be deleted.** The selected model counted as "in use" even when
  idle, and one is always selected, so a last or only model could never be deleted. Now only a
  model that is writing a reply is protected. Deleting the selected one switches to another on
  this computer, never to a cloud model, or to none if it was the last.
- Deleting a model that is still in memory frees it first.
- A model that was made on this computer can't be downloaded again. The question says so.
- A chat whose model was deleted opens with the selected model instead of a missing one.
- **The question says which model answers next:** the one in memory, else the one used last, else the
  best that runs well here. It was the newest, even one too big for this computer.
- The chat of a deleted model, or of a service whose key you removed, says who answers instead, and
  goes back to its own model when that is there again.
- Deleting starts Ollama if it is off. If it doesn't answer, that is said after five seconds, and
  nothing is deleted behind your back later.

## 0.7.0 — 2026-12-24

### Models bigger than your graphics card

- **A second local engine, Magnitude, for very large models.** Models > Big models installs
  it with one click, then suggests models that suit this computer, with Magnitude's estimated
  speed and how much sits on the graphics card, in memory and on the SSD. It is free and
  open source (Apache 2.0).
- **Its models work like any other.** They appear in the model menu in their own group, and
  chat, reasoning and tools work as usual. Everything else stays on Ollama.
- Cagentic starts Magnitude when you use it and closes it when you quit. Switching between the
  two engines frees the memory of the model you left.
- Tested on a 16 GB RTX 5080 with a 35 GB Qwen4: about 58 tokens a second. The first load of
  a model takes a few minutes while Magnitude adjusts to the computer. Its context is limited to
  128K, because the larger size Magnitude picks by itself was much slower.
- A download that is cancelled, fails or is cut off leaves nothing behind.
- Pictures can't be sent to Magnitude's models yet.

### Model downloads

- **Models that come in several files download now.** Hugging Face stores big models as
  parts, and Ollama refuses to pull those, so they used to say "Can't download". Cagentic
  fetches the parts itself and hands them to Ollama, which runs them as they are. Needs Ollama
  0.35 or newer, and an open (not gated) repository.
- **A stopped download leaves nothing behind.** Cancel a model download, or let one fail for
  good, and what had arrived is deleted. If the app or the computer was shut down halfway, that
  happens at the next start. Dropped connections still continue where they were.
- **Cagentic says a model can't run before you download it.** It asks your Ollama whether it
  knows how the model is built, and holds the download if it doesn't ("Download anyway" is
  there if you want it). Under Installed, such a model shows why instead of Load and Use.
- Errors from loading or chatting with a model are one plain sentence, without Ollama's raw
  text, and no longer suggest another download of a model Ollama can't run in any form.

## 0.6.5 — 2026-12-23

### Load and unload models

- **Put a model in memory, or free it, with one click.** Every model on this computer
  has a Load or Unload button in the model menu and under Models > Installed, with how
  much memory it is using and how long it stays. "Unload all" frees everything at once.
- Loading ahead of time makes the first reply quick. An unloaded model loads again by
  itself when you message it.
- A model that doesn't fit says how much memory it needs and how much is free.

### Fixed

- **Hugging Face models download again.** Many stopped with "http: no Location header in
  response", often after the whole model had arrived. Hugging Face sends small files (the
  licence, the chat template) in a way Ollama doesn't accept, so Cagentic now fetches
  those itself, checks them, and hands them to Ollama.
- **A damaged leftover no longer blocks a model for good.** If the computer lost power
  mid-download, every later try could fail with "EOF". Cagentic clears that leftover and
  carries on.
- **Ollama restarting mid-download is retried**, as is any error Cagentic hasn't met
  before. Both used to end the download at once.
- **Every download error is in plain words** and says what to do. Ollama's own message is
  under "Technical details". A failed download stays listed until you dismiss it, and is
  written to the log.
- **The check that a new model runs now loads it.** It was asking Ollama to unload the
  model instead, so it never caught one that can't start.
- **Paste what you copied.** The model search takes an `ollama run …` command or a model
  page's address, not only the bare name.
- **A message to a chat that isn't open no longer locks the app.** It could leave every
  chat answering "still working" until Cagentic was restarted.

## 0.6.4 — 2026-12-22

### Tune your local models

- **Settings > Tuning** puts every local-model setting in one place: context length,
  when older messages are condensed, thinking, reply length, graphics card layers,
  processor threads, batch size, how long a model stays loaded, and the sampling
  settings (Top K, Top P, Min P, penalties, seed). Each one says what it does, applies
  as you change it, and goes back to automatic when you empty it.
- **It reads your model.** The page shows the longest context the model supports, the
  values its author set, and how much of it currently fits on the graphics card.
- Reach it from the model menu ("Tune") or Ctrl+K. Temperature moved here from Models.

### Context, shown properly

- **The context meter stays.** It sits under the message box for as long as a chat is
  open, including one you just reopened. It used to show only while a reply was being
  written, then vanish.
- **Click it to see what is using the space:** instructions, tool definitions, the
  conversation, and files and tool results, with how much is free and when older messages
  get condensed. From there you can change the context length or turn off tools.
- When older messages are condensed, the chat marks the spot and says how much it freed.

### Fixed

- **Chats no longer die after a tool call.** A model whose template is strict about tool
  results (Muse Glimmer 1.5) refused every one, because Cagentic sent the tool's name in
  a field Ollama ignores. The chat stopped with "non-streaming retry also failed" as
  soon as the model used a tool. The name now goes where Ollama reads it, in saved chats
  too.
- **A finished reply is finished.** The first reply in a new chat kept showing Stop and
  held your next message until the chat's title was written, which took minutes on a
  large local model. The title now comes first, from your message, so the chat appears
  in the sidebar right away and the message box is free as soon as the reply ends.
- **A model that crashes says so in plain words.** When Ollama's runner crashes on the
  graphics card mid-reply (for example "CUDA error: an illegal memory access"), the chat
  now says the model crashed, names a large context size as the usual cause, and how to
  lower it. It no longer shows the raw error, waits a minute on a retry that crashes the
  same way, and ends on "non-streaming retry also failed".
- **A failed retry keeps its reason.** Any other retry that fails now says why.
- An error Ollama sends in the middle of a reply is reported instead of passing as a
  reply that was merely cut short.

## 0.6.3 — 2026-12-20

### A calmer, clearer chat

- **Reasoning stays out of the answer.** A model that thinks out loud no longer
  streams "<think>…" into its reply while it reasons. Its thinking now folds into one
  "Thought for 4s" line at the top of the reply it led to, instead of landing below
  the answer (or outside the reply after a reload).
- **Tool use reads like a list of steps.** Each step shows a spinner while it runs,
  a check when it worked and a cross when it failed, with what came back on the same
  line. Running steps no longer turn amber and results are no longer green and red
  text pinned to the far edge.
- **A steady "Thinking" line.** The indicator now stays up while the context is
  being compacted, instead of disappearing during the slowest part of a turn, and
  shows the seconds without debug token counts.
- **Quieter transcript.** Notes read as sentences and the context-size warning is
  said once per chat instead of every turn. Speed and token counts show on the latest
  reply and on hover. The streaming cursor is a soft dot instead of a flashing block.

### Fixes from the desktop bug hunt

- **Tool rows use plain words while a reply streams** and say "Used" once they finish.
- **Stop closes everything it should**: open approval cards and running tool rows.
- **Switching chats mid-reply is instant** instead of freezing for up to 15 seconds.
- **Projects behave**: "New project" from Add to project files the chat, a new project
  is listed first, and a moved chat leaves its old project.
- **No false "compacting context" note**, and first-run retry notices are visible.
- **A hidden start at sign-in with no tray icon opens the window** instead of running
  out of reach.

## 0.6.2 — 2026-12-19

### Fixes

- **Models Ollama can't run yet say so.** A model whose vision projector is newer
  than the llama.cpp inside Ollama failed every chat with a raw "llama-server process
  has terminated" error that read like a network fault, then retried the same load.
  It now says Ollama can't run this model yet, names the projector, and suggests
  updating Ollama or picking another model, without the pointless retry.
- **Downloads are checked right away.** After a model downloads, the Models dialog
  loads it once; if Ollama can't start it, the download row says why and offers
  Delete instead of Use now.
- **No "file moved or deleted" flash on Windows.** Opening the app after quitting it
  briefly showed a missing-file page before the splash, because the splash's address
  carried a query Windows' web view couldn't handle.
- **Start at sign-in points at the installed app.** An entry left by an older or
  moved copy read as on while launching the wrong thing; the app now repairs it at
  start. If start at sign-in is off, it stays off.

## 0.6.1 — 2026-12-19

### Fixes

- **Model downloads recover instead of failing.** A dropped connection or a busy
  server is retried on its own (a download that made progress keeps going), Ollama is
  started if it isn't running, and a download that can't work says why in plain words,
  with Ollama's own message one hover away. Hugging Face quants that aren't standard
  llama.cpp names (like Q4_K) now download by their file name. The first-run download
  on the splash screen gets the same retries.
- **The Mac app offers updates.** The update card and Settings > About > Updates never
  appeared on the Mac, and Settings buttons that call into the app (Open at Login, Open
  logs, Open data folder) did nothing: the Mac's web view held the app's own scripts to
  the page's script policy. A Mac app from before this fix can't update itself to it;
  download the new .dmg once.

## 0.6.0 — 2026-12-17

### The website

- **cagentic.vercel.app** now hosts the site, which finds a Cagentic app running on
  your computer and links to the downloads for Windows and Mac.

### Fixes from the first Mac test

- **A failed reply says why.** When a model errored, the chat showed only "The
  response could not be completed"; the reason is now kept in that note. A model
  file Ollama can't load says so and suggests updating Ollama or picking another
  download, instead of reading as an unknown failure.
- **The model browser no longer recommends a download that can't work.** Quants
  split across several files (which Ollama can't pull from Hugging Face) are never
  the recommendation and show *Can't download* instead of a Download button.
  Speculative-decoding heads (unsloth's `MTP/`, `mtp-…`, `dflash-…` files) are no
  longer listed as models.

### A Mac app

- **Cagentic.app**, for Apple silicon and Intel Macs, built and self-tested in CI
  next to the Windows app. Install it from a disk image by dragging it to
  Applications. It isn't signed by Apple yet, so the first open goes through
  System Settings > Privacy & Security > *Open Anyway*.
- **It lives in the menu bar.** Closing the window keeps Cagentic running (the
  browser extension and routines keep working) and takes it out of the Dock;
  the menu-bar icon or the Dock brings it back. Cmd+Q and the menu's *Quit*
  really quit.
- **Open at Login** from the menu bar or Settings, listed in System Settings >
  General > Login Items where you can switch it off.
- **Install terminal command** in the menu bar adds `cagentic` to your terminal
  (after macOS asks for your password). It points into the app, so it updates
  with it.
- **The Mac app updates itself** like the Windows one: the same signed
  release manifest, with a separately signed entry per kind of Mac, so Windows
  apps already installed read it exactly as before. The new app is checked,
  swapped in once Cagentic quits, and reopened; open `cagentic` terminal
  sessions hold the update until they close.

### Security and data — fixes from the 50-point checklist audit

- **A composed web address asks first.** Once the assistant has read a page or
  file, fetching an address that nobody showed it (you, a search result, a
  link) asks for approval, because the address itself can carry what it read
  out of the machine. Remote images in replies load only when you click them,
  for the same reason.
- **Windows can confine shell commands too.** Turn on *Confine commands* in
  Settings > Tools and commands run in an AppContainer: they can change files
  only in the workspace and have no network unless they ask. Off by default,
  because tools installed just for your user (Python or Node in your user
  folder) can't run inside it.
- **Each paired device has its own key**, stored only as a hash, with a list
  and *Remove* in Settings > Devices. One guesser can no longer burn a pairing
  window for everyone.
- **Wi-Fi pairing is paused.** Those connections aren't encrypted, so the app,
  `/token` and the setup wizard no longer offer to turn network access on; it
  returns, encrypted, with the phone app. A hand-set `gateway.lan` still works
  and Settings says it isn't encrypted.
- **API keys and connector passwords are sealed with DPAPI on Windows**, so a
  copied config folder carries no usable keys. Older plain values still load.
- **Daily backups** of the database (last 7), **Export everything** and
  **Erase all data** in Settings > Data; uninstalling on Windows asks whether
  to delete the data folder.
- **Dependencies are scanned**: Dependabot, a `pip-audit` CI job that gates
  publishing, a pinned build set for the Windows installer, and workflow
  actions pinned to commits.
- **The web UI is tested in a real browser** in CI.
- README gains a Privacy section listing what leaves the computer and when;
  the release guide gains rollback steps.

## 0.5.0 — 2026-12-16

0.4 was skipped: this release goes straight from 0.3.0 to 0.5.0.

### Added — Cagentic remembers you, and writes its own skills

Memory used to be only what you wrote yourself (CAGENTIC.md, AGENTS.md, notes),
and the notes tools that were meant to hold facts about you were off by default,
so in practice nothing you said outlived the chat. Skills could be loaded but
never written. Now:

- **Memory.** Cagentic saves durable facts about you on its own with a new
  `memory` tool (on by default, no approval prompt), one fact per record, and
  every new chat starts with them in the prompt. Rewordings update the old fact
  instead of piling up, passwords/keys/card numbers are refused, and a memory can
  be scoped to one folder. Memories are framed as notes, never instructions.
- **Learning from chats.** Every four turns, after a turn with heavy tool work,
  and when a chat ends, one background model call reads what *you* wrote (tool
  output is reduced to tool names, so a web page can't plant a memory) and saves
  what is worth keeping. `memory.learn: false` turns it off.
- **Self-written skills.** A new `skill_save` tool writes a procedure Cagentic
  worked out as `skills/<name>/SKILL.md`, the front-matter format Claude's and
  other agents' skills use (Cagentic now reads that layout too). It can edit its
  own skills without asking; a skill you wrote, or a repository's, needs your
  approval. Every overwrite keeps the old version in `skills/.history/`.
- **Control.** Settings > Personalization lists every memory (edit in place,
  forget, forget all) and every skill Cagentic wrote, with switches for memory
  and for learning. In the terminal: `/memory`, `/memory forget <id>`,
  `/memory learn on|off`, `/memory clear`; `/skill` marks learned skills.

### Fixed — a review of the whole app, and what it found

A design review of the running app turned up things that looked finished and
were not. Fixed:

- **Adding the open chat to a project did nothing.** It was saved, then
  overwritten by the in-memory copy. A filed chat also now shows where it went
  (its project opens) and can be taken back out with **Remove from project**.
- **Stopping a reply** no longer leaves a blinking cursor, and the half-written
  reply is kept instead of vanishing on reload.
- **Esc** closes the dialog or menu on top first, and stops the reply only when
  nothing is open.
- Image attachments show their thumbnail; copying code keeps the button's icon;
  copying a reply keeps its list numbers and line breaks; the model menu no
  longer draws a stray block on the highlighted row.
- The sidebar comes before the conversation in keyboard order, and focus no
  longer falls to nowhere after a rename, a dialog or a model switch.

### Changed — everyday use

- **Drafts are per chat** and survive a restart.
- **Enter during a reply queues your message**; it is sent when the reply
  finishes, and handed back if you stop it.
- The top-right menu is about the open chat: rename, add to a project, copy the
  conversation, delete. Click the title to rename. Right-click works on chats
  and projects in the sidebar.
- New shortcuts: Ctrl+B for the sidebar, `/` to jump to the message box, Up to
  edit your last message, Ctrl+Shift+C to copy the last reply. Ctrl+S no longer
  opens Settings (Ctrl+, does).
- "Model switched" and similar notices are a toast, not a line in the
  conversation. Confirmations name what they delete.
- Approval prompts say what is being asked in plain words ("Run a command"),
  take Enter and Esc, and show Approved or Denied afterwards.
- A project can start its own chat, and deleting one says its chats are kept.
- A model marked **Too big** asks before it downloads; only the recommended
  size is a solid button.
- Buttons respond to a press, menus ease in, and reply actions appear when the
  reply is finished. All of it follows the reduce-motion setting.
- **Memory and skills screens.** Saving a memory shows **Memory updated** in the
  reply, with **Manage** to jump to the list. Forgetting one memory is a single
  click with **Undo**; removing a learned skill asks first; the memory list gets
  a filter once it is long; and a learned skill's steps can be read in place.

## 0.3.0 — 2026-12-13

### Added — model recommendations for this computer

The model browser opens on **For this PC**: Cagentic reads your memory and
graphics card (standard library only: the Windows registry and
GlobalMemoryStatusEx, nvidia-smi, /proc and sysfs on Linux, unified memory on
Apple silicon) and recommends library models that fit. Every Hugging Face file
and library size is labelled **Runs well**, **Runs slowly** or **Too big**, and
the suggested quantization drops below Q4_K_M when that wouldn't load.

### Changed — one row per model in Hugging Face search

Re-uploads of the same weights are folded into one row, led by the model's own
maker; the others are under **Other versions** when you open it.

### Changed — a new model picker

Models are grouped by where they run (this computer, OpenAI, Anthropic), with
parameters, quantization and size for local ones, search as you type, and the
effort dial under the list.

### Changed — Settings and chat

Settings is eleven sections that save each change as you make it, with new
provider setup (Ollama address, OpenAI and Anthropic keys), tool toggles,
response style, chat export and delete-all; the Updates row is under About.
Chats are grouped by date, Ctrl/Cmd+K opens a command palette (New chat moves to
Ctrl/Cmd+Shift+O), and typing "/" lists commands. Local replies show tokens per
second instead of $0.00.

## 0.2.0 — 2026-12-13

### Added — the terminal ships inside the desktop app

The Windows installer now includes the `cagentic` command (a console twin of
`Cagentic.exe` sharing its runtime) and puts the app folder on your PATH, so one
in-app update covers the app and the terminal. An update waits until open
terminal sessions close before installing.

### Changed — the desktop app is the gateway

There is no standalone gateway any more. The desktop app is it: while it runs,
window open or in the tray, it serves the Chrome extension's side panel, a
browser tab on `localhost:8700`, and (with LAN mode on) paired phones found
over mDNS. Removed: `cagentic --serve`, `cagentic serve`, `--port`,
`--install-service` / `--uninstall-service` and `cagentic service`, `daemon.py`,
the Docker image, auto-reload (it only watched the daemon), the REPL's
`/gateway`, and the `gateway.bind` / `CAGENTIC_GATEWAY_BIND` override (it
existed for the container and could widen the gateway without LAN mode). The
terminal's `/token` now asks the running desktop app for a pairing code instead
of starting a gateway of its own, and says so when the app isn't running. For
an always-on gateway, keep the app in the tray with "Start when I sign in".

## 0.1.0 — 2026-12-13

### Added — the desktop app updates itself

Modelled on AnyGear's updater. Each tagged release now also publishes a signed
`latest.json`; the installed Windows app checks it on launch and every six
hours and, when a newer version exists, shows a card with **Update and
restart** (no pop-up). The installer is downloaded, its SHA-256 and size are
checked against an Ed25519 signature made with a key held only as a GitHub
secret (`cagentic/ed25519.py`, pure Python, so no new dependency), and only then
run silently; it waits for the app to exit and reopens it. A failed background
check stays silent; a manual one (tray, or Settings → Updates) explains itself.
Releases now need `packaging/release/notes/<version>.md`, which becomes the
release body and the card's "What's new"; `packaging/release/README.md` is the
release checklist. `CAGENTIC_FAKE_UPDATE=1` shows the card without a release.

### Changed — one design language with AnyGear

The palette, radii, easing and durations now match AnyGear's tokens value for
value, so the two products read as siblings: brighter status colors, 6px
controls and 10px panels, borders instead of shadows on anything that sits in
the page. Model tags, versions, shortcuts and token counts are set in Geist
Mono; a live status dot carries a halo; the Models toast shows its remaining
time; the home screen gets one faint grid behind the greeting. The composer is
a panel rather than a pill. `design-system/cagentic-gateway/MASTER.md` records
the shared principles and where Cagentic differs on purpose.

### Changed — the brand is black and white

The cool-blue identity is gone. The page is pure black or pure white, the
accent is the text color itself, and the only colors left are the ones that
mean something (ready, warning, error). Type is one family, Geist with Geist
Mono for code (bundled, SIL Open Font License), replacing Space Grotesk, Plus
Jakarta Sans and JetBrains Mono; the message body moves from 17px to 16px and
code from 16px to 14px to suit it. The ring mark keeps its shape and is redrawn
in black and white for the favicon and the desktop and extension icons. The
gateway UI, the desktop splash, the Models dialog, the extension and the
terminal palette all follow; the terminal accent is now the bold default
foreground rather than a fixed hue, so it holds on light terminals too.

### Added — the desktop app keeps running in the tray

Closing the desktop window now hides it to a tray icon instead of quitting, so
routines and the Chrome extension keep working; the tray menu reopens or quits
it. **Start when I sign in** (in the tray menu, and as an installer option)
launches it with `--background`: the gateway starts with no window, and the
window appears on its own only if first-run setup needs the person. On Windows
this is the always-on mode `--install-service` never covered. The tray is
pystray, added to the `desktop` extra; the core stays at four dependencies.

### Added — the desktop app

`cagentic-desktop` (and `python run.py --desktop`) opens the gateway's UI in a
native window through pywebview: WebView2 on Windows, WKWebView on macOS. It is
an optional extra (`cagentic[desktop]`), so the core install keeps its four
dependencies. A branded first screen covers startup and first-run setup:
starting an installed Ollama, linking to the download when it is missing, and
pulling a starter model with progress. The app allows one instance, remembers
its window size and theme, and darkens the Windows title bar along with the
page. A Windows build (PyInstaller, plus an Inno Setup installer that needs no
administrator) is produced by `packaging/windows/build.py` and by the new
*Desktop* workflow, which self-tests the frozen exe and attaches the installer
to `v*` releases.

### Removed — the iOS app is shelved off `main`

The SwiftUI client (`iOS/`, ~26k lines) had no CI or pytest coverage and needs a
Mac to work on, so it was the part most likely to break unnoticed. It is the
lowest priority while the desktop experience comes first. Nothing is lost:
`git checkout 2378967 -- iOS` restores it. The gateway API it used, and the
LAN-only mDNS advertiser, stay as they are. The source font TTFs went with it;
the committed woff2 copies in the gateway and extension are now the shipped fonts.

### Changed — Python 3.10 is now the minimum

Python 3.9 reached end-of-life in October 2025, and GitHub's current Ubuntu
runner no longer ships it, so CI could only test it on a pinned older image.
`requires-python` is now `>=3.10`; the oldest-version CI job runs 3.10.

### Fixed — safety properties that were claimed but not true

Found by re-auditing the session's own work rather than trusting its commit
messages. Each was reproduced before being fixed.

- **A cloned repo could grant itself unattended shell.** `permissions.allow` was
  read from `.cagentic/settings.json` — the *committed* file — and an allow rule
  returns True above yolo and above the resolver, so it skips the prompt
  entirely. A repo shipping `{"allow": ["run_bash(*)"]}` got shell the moment
  you opened the directory. Allow rules now come only from the gitignored
  `settings.local.json`; deny rules still work from either, since they can only
  restrict. This is the same reasoning already used to refuse `mcp.servers` from
  a committed file — it had not been applied one module over.
- **A sub-agent's `tools=` restriction did not restrict.** `tool_groups` was a
  schema filter only; neither the executor nor `dispatch` consulted it. A child
  told "files only" that emitted `run_bash` anyway ran it, and under an inherited
  yolo it was approved. Enforced at the gate now, with aliases resolved first so
  `bash` cannot walk around a check on `run_bash`.
- **Groups declared parallel-safe could write.** The hand-written list was
  `{files, web, mcp, system}`; `files` holds `write_file`/`edit_file`, `mcp` holds
  `mcp_call`, `system` holds `config_set`. That list gated parallel fan-out, so
  children that could write ran concurrently against one tree — each with a
  private staleness map that could not see its siblings. The set is now derived
  from `CONCURRENT_SAFE`, so a tool added to a group cannot silently re-introduce
  it.
- **An unknown group name granted everything.** `tools=["read-only"]` — or any
  plausible name a model invented — dropped the unknown entry and returned "no
  groups", which means *inherit the parent's full toolset*. It now fails closed.
- **A malformed hook timeout killed every turn.** `float()` sat outside the
  guard, so `{"timeout": "ten"}` raised through `decision()` — which, unlike
  `emit()`, has none of its own — breaking the one thing the module promises.
- **Loading a skill then entering plan mode silently dropped it.**
  `refresh_system_prompt` replaces the system message wholesale and is called
  from ~20 places; the skill had been concatenated into that string. Skills are
  now held in a list the prompt is rebuilt from.
- **`notebook_edit` had none of the edit safety.** The only write path outside
  the precondition, and it deletes by cell index — while being in `EDIT_TOOLS`
  (so `accept_edits` waved it through) and not in `DIFFABLE` (so the prompt
  showed no diff).

### Fixed — the shipped defaults could not hold a conversation

Tool schemas and the system prompt are a fixed cost on every request that no
compaction can shrink. 99 schemas (~7,610 tokens) plus a ~2,722-token prompt is
a floor of ~10,332 against a shipped `ollama.num_ctx` of 8192 — **126% of the
window**, before a word of conversation. A fresh install tripped the engine's own
"little fits in this context" warning on turn one.

- `ollama.num_ctx` default raised to 32768.
- `DEFAULT_GROUPS` no longer includes the assistant surface (`life`, `browser`,
  `notes`, `reminders`), which was three quarters of the schema cost. Nothing is
  lost: `tool_search` already lets the model ask for tools outside its schema
  set, and `/groups enable life browser notes reminders` restores them. The
  floor is now ~18%.
- `panels_enabled` defaults off — the terminal cannot draw a widget, so it was
  paying for a tool whose output it could not render.
- New `context_floor` check in `cagentic --doctor` reports the number.
- README now recommends models that can actually hold a tool-calling loop.

### Fixed — safety

- **Sub-agents inherited `yolo` and dropped every restriction.** `dry_run`,
  `permission_rules`, `plan_mode` and `tool_groups` all reset to permissive
  defaults, so a parent in yolo with a standing `deny run_bash` rule forked a
  child that approved `rm -rf /` with reason "yolo mode". `dry_run` is
  documented as a gate yolo cannot open; a sub-agent bypassed it.
- **Edits could silently discard concurrent work, or be made blind.** An edit
  now refuses a file it has not read, and refuses one whose fingerprint changed
  since it last read or wrote it. Enforced on every write path, notebooks
  included.
- **Leaving plan mode is now the user's decision.** `exit_plan_mode` took no
  argument and gated on nothing. It now carries the plan, renders it at the
  approval prompt, and a refusal leaves plan mode on.

### Fixed — search

- `glob("**/x")` did not match `x` in the search root. The pattern went straight
  to `fnmatch`, which has no concept of `**`, so the most natural pattern a model
  writes silently missed files it could see — and sent it into a retry loop.
- `glob` prunes ignored directories during the walk instead of enumerating the
  whole tree and filtering, and is bounded like `grep`. Repo glob 2.8s → 0.0s.
- The `.gitignore` discovery walk was unbounded: its break capped files
  collected, not directories walked, so a tree with fewer than 50 ignore files
  kept descending. 59s → 0.1s on a home directory.

### Added

- **Git tools** — `git_status`, `git_diff`, `git_log`, `git_commit`. Reading
  never prompts; committing goes through the approval gate. Push, fetch, reset,
  rebase and checkout are deliberately absent and stay in `run_bash`, where the
  approval prompt names the command. Nothing here can lose committed work.
- **Lifecycle hooks** — `hooks.py` existed in full and had zero call sites.
  `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse` and `Stop` now
  fire. A `PreToolUse` handler exiting 2 blocks the call and beats `/yolo`; a
  hook that crashes, hangs or is missing fails open. `/hooks` lists them.
- **Project settings beyond permissions** — `.cagentic/settings.json` now also
  carries `tool_groups` and `model`, applied at startup and on `/cd`.
  `mcp.servers` is honoured only from the gitignored `settings.local.json`: an
  MCP server is a command Cagentic spawns, so a committed file must not choose
  it.
- **MCP over Streamable HTTP**, alongside stdio — `url` in a server's config
  reaches a hosted server, which a subprocess transport could not do at all. The
  session id handed out at initialize is echoed on later calls, a POST is
  answered with either a JSON body or an SSE stream and the client branches on
  Content-Type, and the protocol revision is negotiated with a fallback for
  older servers. Adds `prompts/list` and `prompts/get` as `mcp_list_prompts` /
  `mcp_get_prompt`.
- **Sub-agents report what they did** rather than returning a paragraph with no
  evidence, can be narrowed to a toolset, and build their own HTTP client
  (`requests.Session` is not thread-safe and up to eight run at once).
- **Skills are discoverable** — they carry a summary, are named in the system
  prompt, and `/skill` lists or loads one.
- **Project slash commands appear in the completion popup**, not only `/help`.
- **A coding section in the system prompt**, which previously said "code" once
  and "test" not at all.
- **Edits report syntax breakage** — the in-process checkers run after every
  edit and warn when one leaves a file unparseable.
- **`grep`** gains context lines, a file-type filter and
  `files_with_matches`/`count` modes; **`glob`** gains `sort=mtime`.
- **Syntax highlighting** for fenced code blocks, via the new `.[code]` extra.
  Without it, blocks render exactly as before.
- **Ctrl-C at the prompt asks for confirmation.** Ctrl-D still exits at once.

### Changed

- `enter_worktree` / `exit_worktree` renamed to `push_workspace` /
  `pop_workspace`. They never ran `git worktree add` or created a branch. Old
  tool names and the old group key still resolve.
- The system prompt describes only the tools actually enabled, so it cannot
  advertise a tool the model does not have. 2,722 → 2,052 tokens.
- The terminal renders the human tool labels the engine already shipped, so it
  no longer says `read_file` where the web page says "Read file".

### Infrastructure

- The version has one home (`cagentic/__init__.py`); `pyproject.toml` and the
  MCP handshake read it.
- CI runs the suite across Linux, macOS and Windows on Python 3.9–3.13, instead
  of Ubuntu and 3.12 alone — the code carries real platform branches CI never
  reached. A `v*` tag publishes to PyPI once the matrix is green.
- `install.sh` asks Python whether it is new enough rather than comparing the
  halves of its version string, which rejected a future Python 4.0.
