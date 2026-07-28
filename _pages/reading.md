---
layout: page
title: Reading
---

<svg style="position:absolute;width:0;height:0;visibility:hidden">
  <defs>
    <filter id="paper" x="0%" y="0%" width="100%" height="100%">
      <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="8" result="noise"/>
      <feDiffuseLighting in="noise" lighting-color="white" surfaceScale="1" result="diffLight">
        <feDistantLight azimuth="45" elevation="35"/>
      </feDiffuseLighting>
    </filter>
  </defs>
</svg>

<div id="shelf-scroll">
  <div id="bookshelf"></div>
</div>
<div id="book-detail"><div class="detail-clip"><div class="detail-inner"></div></div></div>

<style>
#bookshelf, #bookshelf *, #book-detail, #book-detail * {
  background-color: transparent;
  box-sizing: border-box;
}

/* Lets the shelf scroll sideways on narrow screens without clipping the
   books' forward lift, which needs vertical overflow to stay visible. */
#shelf-scroll {
  overflow-x: auto;
  overflow-y: visible;
  scrollbar-width: thin;
  padding-bottom: 4px;
}

#bookshelf {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  width: max-content;
  min-width: 100%;
  padding: 40px 2px 0 2px;
  border-bottom: 1px solid rgba(22, 23, 26, 0.22);
}

/* --- Book ------------------------------------------------------------- */

/* Each button is a viewport onto one book. Closed it is exactly as wide as
   the spine; open it widens to the cover, so neighbours slide aside. */
.book-btn {
  position: relative;
  flex-shrink: 0;
  width: var(--t);
  height: var(--h);
  perspective: 1400px;
  -webkit-perspective: 1400px;
  border: none;
  padding: 0;
  margin: 0;
  outline: none;
  cursor: pointer;
  transition: width 200ms ease 60ms;
}

.book-btn:focus-visible {
  outline: 2px solid #0000ff;
  outline-offset: 6px;
}

.book-btn.open {
  width: calc(var(--cw) + var(--t) / 2);
}

/* The book pulls forward out of the row first, then turns. Reversed on the
   way back. Timings ported from complete-shelf's browse phases. */
.book-lift {
  position: absolute;
  inset: 0;
  transform-style: preserve-3d;
  transform: translateZ(0);
  transition: transform 110ms ease-in 140ms;
}

.book-btn.open .book-lift {
  transform: translateZ(64px);
  transition: transform 110ms ease-out 0ms;
}

/* Pivots about the spine edge, the way a book turns when you tip it out. */
.book-turn {
  position: absolute;
  top: 0;
  left: calc(var(--t) / 2);
  width: var(--cw);
  height: var(--h);
  transform-style: preserve-3d;
  transform-origin: left center;
  transform: rotateY(90deg);
  transition: transform 140ms ease 0ms;
}

.book-btn.open .book-turn {
  transform: rotateY(0deg);
  transition: transform 140ms ease 110ms;
}

.book-face {
  position: absolute;
  top: 0;
  left: 0;
  height: 100%;
  overflow: hidden;
  backface-visibility: hidden;
  -webkit-backface-visibility: hidden;
  filter: brightness(0.8) contrast(2);
}

/* Left face of the box. */
.book-face.spine {
  width: var(--t);
  transform: translateX(calc(var(--t) / -2)) rotateY(-90deg);
  display: flex;
  justify-content: center;
}

/* Front face of the box, sitting half a thickness proud of centre. */
.book-face.cover {
  width: var(--cw);
  transform: translateZ(calc(var(--t) / 2));
}

.book-face.cover img {
  width: 100%;
  height: 100%;
  display: block;
  margin: 0;
  max-width: none;
  object-fit: cover;
}

.spine-title {
  margin-top: 14px;
  font-family: "DM Sans", system-ui, -apple-system, sans-serif;
  font-size: 1.02rem;
  font-weight: 500;
  writing-mode: vertical-rl;
  user-select: none;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-height: calc(var(--h) - 28px);
  position: relative;
  z-index: 3;
}

.paper-tex {
  pointer-events: none;
  position: absolute;
  inset: 0;
  z-index: 50;
  opacity: 0.4;
  filter: url(#paper);
}

.crease {
  pointer-events: none;
  position: absolute;
  top: 0;
  left: 0;
  bottom: 0;
  width: 100%;
  z-index: 50;
  background: linear-gradient(to right, rgba(255,255,255,0) 2px, rgba(255,255,255,0.5) 3px, rgba(255,255,255,0.25) 4px, rgba(255,255,255,0.25) 6px, transparent 7px, transparent 9px, rgba(255,255,255,0.25) 9px, transparent 12px);
}

/* --- Detail panel ----------------------------------------------------- */

#book-detail {
  display: grid;
  grid-template-rows: 0fr;
  transition: grid-template-rows 320ms ease;
}

#book-detail.show {
  grid-template-rows: 1fr;
}

.detail-clip {
  overflow: hidden;
  min-height: 0;
}

/* No rule here - the shelf's own baseline already separates it. */
.detail-inner {
  margin-top: 30px;
  opacity: 0;
  transform: translateY(6px);
  transition: opacity 200ms ease, transform 200ms ease;
}

#book-detail.show .detail-inner {
  opacity: 1;
  transform: none;
  transition-delay: 120ms;
}

.detail-inner.swapping {
  opacity: 0;
  transition-delay: 0ms;
}

.detail-inner h2 {
  max-width: 30ch;
  margin: 0;
  text-wrap: balance;
  font-size: 1.6rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.15;
  color: #111;
}

.detail-author {
  margin: 10px 0 0 0;
  color: #888;
  font-size: 0.92rem;
}

.detail-desc {
  max-width: 62ch;
  margin: 26px 0 0 0;
  padding-top: 20px;
  border-top: 1px solid rgba(22, 23, 26, 0.12);
  color: #444;
  font-size: 1.06rem;
  line-height: 1.75;
}

@media (prefers-reduced-motion: reduce) {
  .book-btn,
  .book-lift,
  .book-turn,
  #book-detail,
  .detail-inner {
    transition-duration: 1ms !important;
    transition-delay: 0ms !important;
  }
}
</style>

<script>
(function() {
  /* height/thickness give each book its own physical size, so the row reads
     as a shelf rather than a swatch strip. ratio is the cover's true aspect,
     used to size the front face without distorting the artwork.
     NB: the compress layout strips newlines, so // comments would comment out
     the rest of this script. Block comments only. */
  var books = [
    {
      title: "Sapiens A Brief History of Humankind",
      author: "Yuval Noah Harari",
      coverId: "8634250",
      localCover: "sapiens",
      spineColor: "#faf1ef",
      textColor: "#111111",
      height: 224, thickness: 40, ratio: 0.652,
      desc: "yuval noah harari is this israeli historian who basically wrote the book on how we went from being just another ape to running the whole planet. the core idea that blew my mind is that humans dominate because we can cooperate in massive numbers through shared myths - things like money, nations, religions, corporations - none of these actually exist except in our collective imagination. he calls it the cognitive revolution, when we started telling stories and believing in things we can't see or touch. the agricultural revolution gets absolutely roasted - he calls it history's biggest fraud because we thought we domesticated wheat but wheat actually domesticated us, chaining us to backbreaking farm work and worse diets. he goes through empires, science, capitalism, all of it, showing how these imagined orders shape everything. some people say he oversimplifies stuff and cherry-picks evidence, which is fair, but honestly it completely changed how i think about why society works the way it does. like once you see that money is just a shared story we all believe in, you can't unsee it."
    },
    {
      title: "Why We Sleep",
      author: "Matthew Walker",
      coverId: "8814155",
      localCover: "why-we-sleep",
      spineColor: "#0b2545",
      textColor: "#f0f0f0",
      height: 216, thickness: 34, ratio: 0.656,
      desc: "this book by matthew walker, a berkeley sleep scientist, completely changed how i think about sleep. it's not just some optional thing we do - it's super important for staying healthy and literally not dying early. if you sleep less than 6 hours, you're basically screwed with way higher risks of cancer and alzheimer's, plus your brain works like you're drunk. the book explains how the first half of sleep stores facts while the second half connects ideas and helps creativity. walker says we need 7-9 hours and should avoid screens before bed, keep rooms cool, stop caffeine after noon, and stay consistent with sleep times even on weekends. some people say he exaggerates stuff a bit, but honestly it made me realize sleep matters way more than i ever thought."
    },
    {
      title: "Artificial Intelligence A Guide for Thinking Humans",
      author: "Melanie Mitchell",
      coverId: "9333846",
      localCover: "ai-guide",
      spineColor: "#c2c2c6",
      textColor: "#111111",
      height: 212, thickness: 32, ratio: 0.666,
      desc: "melanie mitchell is this computer scientist who teaches at portland state and does research at the santa fe institute. in this book, she breaks down how ai actually works versus all the crazy hype we hear about it. she digs into machine learning, neural nets, deep learning and all that, but keeps coming back to this idea that current ai is just really good pattern matching without any real understanding. like it can do impressive stuff but has no clue what it's actually doing. she calls this the barrier of meaning - where ai can't really understand context or common sense or make the kind of connections humans easily do. she points out how brittle these systems are and how they can fail in super weird ways. the book was written before chatgpt but it's still super relevant and honestly makes complex stuff easy to get without dumbing it down too much."
    },
    {
      title: "In Search of Lost Time",
      author: "Marcel Proust",
      coverId: "12332709",
      localCover: "in-search-of-lost-time",
      spineColor: "#513b2c",
      textColor: "#f0f0f0",
      height: 230, thickness: 52, ratio: 0.627,
      desc: "marcel proust was this french writer who basically created the ultimate novel about memory and time - like, this thing is seven volumes and over 4,000 pages total, and the first volume alone is a masterpiece. the whole thing starts with the famous madeleine cookie scene where the narrator dips a cookie in tea and suddenly remembers his entire childhood, which launches this massive exploration of how memory works and how the past lives inside us. proust's big insight is that our real life exists in these moments when the past suddenly comes flooding back through random triggers - a smell, a taste, a sound - and time basically collapses. he calls it involuntary memory, and it's way more powerful than just trying to remember stuff on purpose. the writing is super dense and the sentences go on forever, which some people find exhausting, but honestly it's like being inside someone's mind as they're actually thinking and remembering. the book completely changed how i understand that memories aren't just stored facts but living things that reshape who we are, and that the present moment is always layered with all these invisible connections to our past."
    },
    {
      title: "Build a Large Language Model From Scratch",
      author: "Sebastian Raschka",
      coverId: "15225524",
      localCover: "build-llm",
      spineColor: "#1f0d13",
      textColor: "#f0f0f0",
      height: 232, thickness: 36, ratio: 0.797,
      desc: "sebastian raschka is a machine learning researcher who decided to just build the whole thing from zero - and i mean from zero. no huggingface, no shortcuts, just numpy and pytorch and a lot of patience. the book walks you through every single component: how tokenization actually works at the byte level, how attention is implemented as actual matrix multiplications, how positional embeddings get baked in, how the training loop updates weights. the part that hit different for me was building the attention mechanism from scratch - you go from 'i kind of understand attention' to 'i can write every line of it myself and explain what each dimension means.' there's also a solid section on pretraining vs fine-tuning and how RLHF fits in. honestly after reading most ML books you still have this gap between the high-level idea and the actual code - this one closes that gap completely. if you're working on anything inference or post-training related, this is the book that makes everything else click."
    },
    {
      title: "The Alignment Problem",
      author: "Brian Christian",
      coverId: "10678431",
      localCover: "alignment-problem",
      spineColor: "#e4ece8",
      textColor: "#111111",
      height: 220, thickness: 42, ratio: 0.688,
      desc: "brian christian spent years interviewing the actual researchers working on making AI systems do what we want - and the picture he paints is simultaneously fascinating and kind of terrifying. the alignment problem is basically: how do you make a machine that pursues the goals you actually have instead of a technically-correct but catastrophically-wrong version of them. he goes through real cases - reward hacking where an RL agent finds absurd shortcuts that technically maximize the reward, specification gaming where the AI does exactly what you asked but not what you meant, brittleness in vision systems that fail on examples a child would get right. the book is structured as a history of the field, so you get context on why researchers started worrying about this stuff and how the conversation evolved. it's not a doomer book and it's not naive either - it's just an honest look at how hard it is to specify human values in a form a machine can optimize for. after spending time on inference bugs and watching models produce confidently wrong output, the core thesis hit closer to home than i expected."
    },
    {
      title: "Project Hail Mary",
      author: "Andy Weir",
      coverId: "11200092",
      localCover: "project-hail-mary",
      spineColor: "#332423",
      textColor: "#f0f0f0",
      height: 222, thickness: 42, ratio: 0.650,
      desc: "andy weir wrote the martian, and this is him doing it again but bigger and weirder. the setup: a guy wakes up alone on a spaceship with no memory of who he is or why he's there, and slowly figures out that he's been sent on a one-way mission to save the earth from an extinction-level event. it's hard sci-fi, which means the science is real and the problem-solving is the whole point - the protagonist is a scientist and he thinks like one, running experiments, forming hypotheses, updating when he's wrong. the thing that makes it work is that it never feels like a textbook - the science is just how this person thinks, the same way a good engineer would work through a production bug. there's also this completely unexpected friendship at the center of the book that lands in a way i didn't see coming at all. genuinely one of the most fun reads i've had - finished it in two sittings and felt good about it for days."
    },
    {
      title: "How to Build a Car",
      author: "Adrian Newey",
      coverId: "13168271",
      localCover: "how-to-build-a-car",
      spineColor: "#024a7a",
      textColor: "#f0f0f0",
      height: 226, thickness: 34, ratio: 0.784,
      desc: "adrian newey is the guy who designed most of the dominant f1 cars of the last thirty years - red bull, mclaren, williams - and this is basically his autobiography told through the cars. what makes it different from a typical sports memoir is that he actually explains the engineering. like genuinely explains it - downforce, aerodynamics, suspension geometry, how changing one part of the car creates three new problems somewhere else. you realize that an f1 car is this impossibly constrained optimization problem where everything trades off against everything else, and the best designers are the ones who can hold the whole system in their head at once. the stories from the paddock are great too - the politics, the crashes, the moments where a design decision you made at the drawing board shows up at 200mph. but the thing that stayed with me is how newey thinks about problems: always going back to first principles, never accepting that something has to be the way it's always been done. honestly reads like a masterclass in engineering thinking wrapped in an f1 story."
    },
    {
      title: "The Secret",
      author: "Rhonda Byrne",
      coverId: "845815",
      localCover: "the-secret",
      spineColor: "#7d4632",
      textColor: "#f0f0f0",
      height: 198, thickness: 26, ratio: 0.792,
      desc: "rhonda byrne's the secret is built around the law of attraction - the idea that your thoughts have a frequency, and what you focus on consistently is what you pull into your life. it's a big claim and a lot of people write it off immediately, but the core practical insight is harder to dismiss: what you think about shapes how you act, and how you act shapes what happens to you. whether that's literally magnetic or just psychology doesn't really matter when the result is the same. the book asks you to be specific about what you want, visualize it clearly, and act as if it's already on its way. the stories can get a bit much and the science it claims isn't science, but underneath all that is something real about intention and attention and how most people spend their mental energy focused on what they don't want instead of what they do. i took from it what was useful and left the rest."
    },
    {
      title: "Thinking Fast and Slow",
      author: "Daniel Kahneman",
      coverId: "13290711",
      localCover: "thinking-fast-and-slow",
      spineColor: "#fefcf5",
      textColor: "#111111",
      height: 214, thickness: 44, ratio: 0.772,
      desc: "daniel kahneman is a psychologist who won the nobel prize in economics, which tells you something about how far the ideas in this book reach. the central framework is two systems: system 1 is fast, automatic, intuitive, always running - it's the one that reads emotions on faces, drives a familiar route, fills in 'bread and' with 'butter.' system 2 is slow, deliberate, effortful - it's the one you use when you're doing mental arithmetic or making a careful decision. the problem is system 2 is lazy and system 1 is overconfident, so most of our decisions are made by a fast system that's full of predictable biases. kahneman goes through dozens of them: anchoring, availability bias, the planning fallacy, loss aversion. the one that hit hardest for me was the planning fallacy - we consistently underestimate how long things will take even when we have direct experience of how wrong our estimates usually are. after reading this i started noticing my own system 1 jumping to conclusions constantly. it doesn't really fix it but at least you know when it's happening."
    },
    {
      title: "Dune",
      author: "Frank Herbert",
      coverId: "11481354",
      localCover: "dune",
      spineColor: "#111111",
      textColor: "#f0f0f0",
      height: 208, thickness: 50, ratio: 0.634,
      desc: "frank herbert wrote dune in 1965 and it's still the best science fiction worldbuilding ever put on paper. the planet arrakis is this desert world that produces the most valuable substance in the universe - spice, which extends life, enables space travel, and basically powers the entire galactic economy. the story follows paul atreides, whose family gets sent to arrakis and then gets absolutely destroyed by court politics, but the real subject of the book is power - how it works, how it corrupts, how people become myths and what that costs them. herbert was thinking about ecology, religion, colonialism, and the danger of charismatic leaders decades before those were fashionable topics. the detail is insane - there's a whole appendix on the ecology of arrakis, the religion, the language. it rewards slow reading. the sequels get progressively stranger and more philosophical, but the first book is just a perfect piece of work. once you've read it you understand why every piece of sci-fi since has been in its shadow."
    },
    {
      title: "The Hitchhiker's Guide to the Galaxy",
      author: "Douglas Adams",
      coverId: "12986869",
      localCover: "hitchhikers-guide",
      spineColor: "#495454",
      textColor: "#f0f0f0",
      height: 196, thickness: 26, ratio: 0.640,
      desc: "douglas adams wrote this as a radio show in 1978 and somehow it became one of the most beloved sci-fi books ever, which makes sense once you read it because there's nothing else quite like it. the earth gets demolished to make way for a hyperspace bypass on a thursday morning, and arthur dent - an ordinary british guy in his dressing gown - gets accidentally rescued by his friend ford prefect, who turns out to be an alien researcher for the hitchhiker's guide to the galaxy, an electronic encyclopedia whose cover says 'don't panic' in large friendly letters. the whole book is like that. it's comedy, but it's comedy that's actually thinking about big questions - the meaning of life, the nature of consciousness, whether the universe is indifferent or just bureaucratically incompetent. the answer to life the universe and everything is 42, which the characters receive with complete sincerity and then spend the rest of the series trying to figure out what the question was. it's short, it's funny, and it makes you think about existence in a way that's somehow less depressing than most philosophy."
    }
  ];

  var shelf = document.getElementById("bookshelf");
  var scroller = document.getElementById("shelf-scroll");
  var detail = document.getElementById("book-detail");
  var detailInner = detail.querySelector(".detail-inner");
  var buttons = [];
  var currentBook = -1;
  var swapTimer = null;
  var revealTarget = null;
  var revealTimer = null;

  function getCover(book) {
    return "/images/reading/" + book.localCover + ".jpg";
  }

  function el(tag, className) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    return node;
  }

  function createBook(book, index) {
    var btn = el("button", "book-btn");
    btn.type = "button";
    btn.setAttribute("aria-expanded", "false");
    btn.setAttribute("aria-label", book.title + " by " + book.author);
    btn.style.setProperty("--h", book.height + "px");
    btn.style.setProperty("--t", book.thickness + "px");
    btn.style.setProperty("--cw", Math.round(book.height * book.ratio) + "px");

    var lift = el("span", "book-lift");
    var turn = el("span", "book-turn");

    var spine = el("span", "book-face spine");
    spine.style.backgroundColor = book.spineColor;
    spine.style.color = book.textColor;
    var spineTitle = el("span", "spine-title");
    spineTitle.textContent = book.title;
    spine.appendChild(spineTitle);
    spine.appendChild(el("span", "paper-tex"));

    var cover = el("span", "book-face cover");
    var img = document.createElement("img");
    img.src = getCover(book);
    img.alt = "";
    img.loading = "lazy";
    cover.appendChild(img);
    cover.appendChild(el("span", "paper-tex"));
    cover.appendChild(el("span", "crease"));

    turn.appendChild(spine);
    turn.appendChild(cover);
    lift.appendChild(turn);
    btn.appendChild(lift);

    btn.addEventListener("click", function() { select(index); });
    return btn;
  }

  function renderDetail(book, index) {
    detailInner.innerHTML = "";

    var title = document.createElement("h2");
    title.textContent = book.title;

    var author = el("p", "detail-author");
    author.textContent = book.author;

    var desc = el("p", "detail-desc");
    desc.textContent = book.desc;

    detailInner.appendChild(title);
    detailInner.appendChild(author);
    detailInner.appendChild(desc);
  }

  /* Nudges the shelf sideways so a newly opened book is fully visible.
     Only touches scrollLeft, so the page never jumps vertically. */
  function revealInShelf(btn) {
    var margin = 12;
    var view = scroller.getBoundingClientRect();
    var box = btn.getBoundingClientRect();
    var delta = 0;

    if (box.right > view.right - margin) {
      delta = box.right - view.right + margin;
    } else if (box.left < view.left + margin) {
      delta = box.left - view.left - margin;
    }
    if (!delta) return;

    if (scroller.scrollTo) {
      scroller.scrollTo({ left: scroller.scrollLeft + delta, behavior: "smooth" });
    } else {
      scroller.scrollLeft += delta;
    }
  }

  /* The shelf can only scroll as far as its current width allows, so revealing
     on a fixed timer races the widening book and gets clamped short. Instead
     wait for the shelf to stop resizing, which is exactly when the scrollable
     range is final. */
  function queueReveal() {
    clearTimeout(revealTimer);
    revealTimer = setTimeout(function() {
      if (revealTarget) revealInShelf(revealTarget);
    }, 80);
  }

  if (window.ResizeObserver) {
    new ResizeObserver(queueReveal).observe(shelf);
  }

  function select(index) {
    clearTimeout(swapTimer);

    if (currentBook === index) {
      buttons[index].classList.remove("open");
      buttons[index].setAttribute("aria-expanded", "false");
      detail.classList.remove("show");
      detailInner.classList.remove("swapping");
      currentBook = -1;
      revealTarget = null;
      return;
    }

    var wasOpen = currentBook !== -1;
    if (wasOpen) {
      buttons[currentBook].classList.remove("open");
      buttons[currentBook].setAttribute("aria-expanded", "false");
    }

    buttons[index].classList.add("open");
    buttons[index].setAttribute("aria-expanded", "true");
    currentBook = index;

    revealTarget = buttons[index];
    queueReveal();

    if (wasOpen) {
      /* Panel is already open - cross-fade the copy instead of collapsing. */
      detailInner.classList.add("swapping");
      swapTimer = setTimeout(function() {
        renderDetail(books[index], index);
        detailInner.classList.remove("swapping");
      }, 200);
    } else {
      renderDetail(books[index], index);
      detail.classList.add("show");
    }
  }

  for (var i = 0; i < books.length; i++) {
    var btn = createBook(books[i], i);
    buttons.push(btn);
    shelf.appendChild(btn);
  }
})();
</script>
