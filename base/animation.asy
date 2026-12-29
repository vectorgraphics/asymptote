/*****
 * animation.asy
 * Andy Hammerlindl and John Bowman 2005/11/06
 *
 * Produce GIF, inline PDF, or other animations.
 *****/

// animation delay is in milliseconds
real animationdelay=50;

typedef frame enclosure(frame);

frame NoBox(frame f) {
  return f;
}

enclosure BBox(real xmargin=0, real ymargin=xmargin,
               pen p=currentpen, filltype filltype=NoFill) {
  return new frame(frame f) {
    box(f,xmargin,ymargin,p,filltype,above=false);
    return f;
  };
}

// A movie has no transparency, so asy's transparent background would come out
// black in the frames: composite each one onto white instead. The enclosure e
// (if any) is applied first, so that its margins are covered too.
enclosure Opaque(enclosure e=NoBox) {
  return new frame(frame f) {
    frame g=e(f);
    fillbox(g,box(min(g),max(g)),white,Fill,above=false);
    return g;
  };
}

struct animation {
  picture[] pictures;
  string[] files;
  int index;

  string prefix;
  bool global; // If true, use a global scaling for all frames; this requires
  // extra memory since the actual shipout is deferred until all frames have
  // been generated.

  void operator init(string prefix="", bool global=true) {
    prefix=replace(stripdirectory(outprefix(prefix))," ","_");
    this.prefix=prefix;
    this.global=global;
  }

  string basename(string prefix=stripextension(prefix)) {
    return "_"+prefix;
  }

  string name(string prefix, int index) {
    return stripextension(prefix)+"+"+string(index);
  }

  private string nextname() {
    string name=basename(name(prefix,index));
    ++index;
    return name;
  }

  void shipout(string name=nextname(), frame f) {
    string format=nativeformat();
    plain.shipout(name,f,format=format,view=false);
    files.push(name+"."+format);
  }

  void add(picture pic=currentpicture, enclosure enclosure=NoBox) {
    if(global) {
      ++index;
      pictures.push(pic.copy());
    } else this.shipout(enclosure(pic.fit()));
  }

  void purge(bool keep=settings.keep) {
    if(!keep) {
      for(int i=0; i < files.length; ++i)
        delete(files[i]);
    }
  }

  int merge(int loops=0, real delay=animationdelay, string format="gif",
            string options="", bool keep=settings.keep) {
    string args=options+" -loop " +(string) loops+" -delay "+(string)(delay/10);
    for(int i=0; i < files.length; ++i)
      args += " "+files[i];
    args += " -alpha Off -dispose Background ";
    int rc=convert(args,prefix+"."+format,format=format);
    this.purge(keep);
    if(rc == 0) animate(file=prefix+"."+format);
    else abort("merge failed");
    return rc;
  }

  void glmovie(string prefix=prefix, projection P=currentprojection) {
    if(!view() || settings.render == 0 || settings.outformat == "html") return;
    fit(prefix,pictures,view=true,P);
  }

  // Export all frames with the same scaling.
  void export(string prefix=prefix, enclosure enclosure=NoBox,
              bool multipage=false, bool view=false,
              projection P=currentprojection) {
    if(pictures.length == 0) return;
    if(!global) multipage=false;
    bool inlinetex=settings.inlinetex;
    if(multipage)
      settings.inlinetex=false;
    frame multi;
    frame[] fits=fit(prefix,pictures,view=false,P);
    for(int i=0; i < fits.length; ++i) {
      string s=name(prefix,i);
      if(multipage) {
        // A page break after the last frame would leave TeX with no material to
        // ship after it, which makes the animate package add a temporary page
        // of its own.
        if(i > 0) newpage(multi);
        add(multi,enclosure(fits[i]));
        // fit() writes a 3D frame to a file of its own; a 2D frame becomes a
        // page and leaves nothing behind.
        files.push(s+"."+nativeformat());
      } else {
        if(pictures[i].empty3() || settings.render <= 0)
          this.shipout(s,enclosure(fits[i]));
        else // 3D frames
          files.push(s+"."+nativeformat());
      }
    }
    if(multipage) {
      plain.shipout(prefix,multi,view=view);
      settings.inlinetex=inlinetex;
    }
  }

  string load(int frames, real delay=animationdelay, string options="",
              bool multipage=false) {
    if(!global) multipage=false;
    string s="\animategraphics["+options+"]{"+format("%.18f",1000/delay,"C")+
      "}{"+basename();
    if(!multipage) s += "+";
    s += "}{0}{"+string(frames-1)+"}";
    return s;
  }

  bool pdflatex()
  {
    return latex() && pdf();
  }

  string pdf(enclosure enclosure=NoBox, real delay=animationdelay,
             string options="", bool keep=settings.keep, bool multipage=true) {
    settings.twice=true;
    if(settings.inlinetex) multipage=true;
    if(!global) multipage=false;
    if(!pdflatex())
      abort("inline pdf animations require -tex pdflatex or -tex xelatex");
    if(settings.outformat != "") settings.outformat="pdf";

    string filename=basename();
    string pdfname=filename+".pdf";

    if(global)
      export(filename,enclosure,multipage=multipage);

    if(!keep) {
      exitfcn currentexitfunction=atexit();
      void exitfunction() {
        if(currentexitfunction != null) currentexitfunction();
        if(multipage || !settings.inlinetex)
          this.purge();
        if(multipage && !settings.inlinetex)
          delete(pdfname);
      }
      atexit(exitfunction);
    }

    if(!multipage)
      delete(pdfname);

    return load(index,delay,options,multipage);
  }

  // Encode the frames into an mp4 movie using ffmpeg, which, unlike
  // ImageMagick's video writer, produces a file that a browser will play.
  // The frames become the pages of one picture, so that TeX runs once rather
  // than once per frame, and are rasterized to the png sequence
  // <prefix>_1.png, ..., composited onto white since a movie has no
  // transparency. They are also rounded down to even dimensions, which yuv420p
  // requires (hence the 0.5 factors: asy reads a "/" in an argument as part of
  // a file name). Any options are appended to the ffmpeg command line,
  // overriding these defaults.
  int mp4(enclosure enclosure=NoBox, real delay=animationdelay,
          string options="", bool keep=settings.keep) {
    if(!global) abort("mp4 movies require global scaling");
    // A multipage picture is shipped in settings.outformat, which asy
    // rasterizes with a pdf TeX engine. Typeset the frames with that engine
    // too: otherwise it converts their eps to pdf on the fly.
    string saved=settings.outformat;
    string savedtex=settings.tex;
    settings.outformat="png";
    if(settings.tex == "latex") settings.tex="pdflatex";
    export(prefix,Opaque(enclosure),multipage=true);
    settings.outformat=saved;
    settings.tex=savedtex;
    // Record the rasterized pages, which purge() removes along with the
    // intermediate files export() recorded.
    for(int i=1; i <= index; ++i)
      files.push(prefix+"_"+(string) i+".png");
    string args="-nostdin -y -loglevel error"+
      " -framerate "+format("%.6g",1000/delay)+
      " -start_number 1 -i "+prefix+"_%d.png"+
      " -vf scale=trunc(iw*0.5)*2:trunc(ih*0.5)*2,format=yuv420p"+
      " -c:v libx264 -crf 18 -preset medium -movflags +faststart -an";
    if(options != "") args += " "+options;
    int rc=ffmpeg(args,prefix+".mp4");
    this.purge(keep);
    if(rc == 0) animate(file=prefix+".mp4");
    else abort("mp4 encoding failed");
    return rc;
  }

  int movie(enclosure enclosure=NoBox, int loops=0, real delay=animationdelay,
            string format=settings.outformat == "" ? "gif" : settings.outformat,
            string options="", bool keep=settings.keep) {
    // ffmpeg ignores loops: an mp4 plays once unless its player loops it.
    if(format == "mp4") return mp4(enclosure,delay,options,keep);
    if(global) {
      if(format == "pdf") {
        export(enclosure,multipage=true,view=true);
        return 0;
      }
      export(enclosure);
    }
    return merge(loops,delay,format,options,keep);
  }
}

animation operator init() {
  animation a=animation();
  return a;
}
