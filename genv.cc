/*****
 * genv.cc
 * Andy Hammerlindl 2002/08/29
 *
 * This is the global environment for the translation of programs.  In
 * actuality, it is basically a module manager.  When a module is
 * requested, it looks for the corresponding filename, and if found,
 * parses and translates the file, returning the resultant module.
 *
 * genv sets up the basic type bindings and function bindings for
 * builtin functions, casts and operators, and imports plain (if set),
 * but all other initialization is done by the local environment defined
 * in env.h.
 *****/

/* Implementation of templated modules:
 *
 *    Translating an access declaration:
 *
 *    access Map(Key=A, Value=B) as MapAB;
 *
 *    run encodeLevel for both A and B
 *    this should give the parent records for each struct
 *    encode pushing the *number* of parents on the stack (i.e., push a
 *        single int)
 *    encode pushing the string "Map/1234567" on the stack
 *    encode call to builtin loadTemplatedModule
 *    also save into MapAB (varinit)
 *
 *    build list of types (or tyEntry?)
 *
 *    also ensure names match
 *
 *    *****
 *
 *    At runtime, loadTemplatedModule pops the string
 *
 *    if the module is already loaded, it pops the levels
 *    and returns the already loaded module.
 *
 *    if the module is not loaded, it leaves the levels on the stack
 *    and calls the initializer for the templated module
 *
 *    it might be easiest to give the number of pushed params as an argument
 *    to loadTemplatedModule (ints and strings have no push/pop)
 *
 *    *****
 *
 *    Translating a templated module
 *
 *    we start translating a file with a list of (name, type) pairs
 *
 *    for each record type,
 *    build variables for each parent level
 *    and encode bytecode to pop the parents off the stack into these vars
 *
 *    build tyEntry for each templated type
 *    if its a record, then use the above variables as ent->v
 *
 *    from here,
 *    translate the file as a module as usual
 *
 *
 */

#include <sstream>

#include <algorithm>

#include "genv.h"
#include "env.h"
#include "dec.h"
#include "stm.h"
#include "types.h"
#include "settings.h"
#include "runtime.h"
#include "asyparser.h"
#include "locate.h"
#include "interact.h"
#include "builtin.h"
#include "dynlib.h"

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace types;
using settings::getSetting;
using settings::Setting;

namespace trans {

genv::genv()
  : imap()
{
  // Add settings as a module.  This is so that the init file ~/.asy/config.asy
  // can set settings.
  imap[symbol::literalTrans("settings")]=settings::getSettingsModule();

  // Translate plain in advance, if we're using autoplain.
  if(getSetting<bool>("autoplain")) {
    Setting("autoplain")=false;

    // Translate plain without autoplain.
    getModule(symbol::trans("plain"), "plain");

    Setting("autoplain")=true;
  }
#ifdef HAVE_LIBGSL
  imap[symbol::literalTrans("gsl")]=trans::getGSLModule();
#endif
}

bool endswith(string suffix, string str)
{
  return std::equal(suffix.rbegin(), suffix.rend(), str.rbegin());
}

// RAII guard that registers `filename` on genv::inTranslation for the duration
// of a module load and removes it again on scope exit. Using a guard (rather
// than a manual push/remove pair) guarantees the entry is removed even when the
// load throws (e.g. a failed dynamic-library load). Otherwise the stale entry
// would make the next import of the same module trip the "recursive loading"
// check in checkRecursion instead of allowing a genuine second attempt.
class inTranslationGuard
{
public:
  inTranslationGuard(mem::list<string>& list, string const& filename)
      : list_(list), filename_(filename)
  {
    list_.push_front(filename_);
  }
  ~inTranslationGuard() { list_.remove(filename_); }

  inTranslationGuard(inTranslationGuard const&)= delete;
  inTranslationGuard& operator=(inTranslationGuard const&)= delete;

private:
  mem::list<string>& list_;
  string filename_;
};

record *genv::loadModule(symbol id, string filename) {
  // Under -noglobalread an import may only read a file that resolves within
  // the module search path: a bare name or a search-path-relative name (e.g.
  // "collections/iter") is fine, but an absolute path or a ".." traversal
  // resolves outside it and is rejected. No-op when globalread is enabled; URL
  // imports are handled by curlEnabled() inside parseFile.
  if(!settings::globalread() && !parser::isURL(filename) && !insearchpath(filename))
    readDisabled();

  // Get the abstract syntax tree
  if (absyntax::file* ast= parser::parseFileOrNull(filename, "Loading")) {
    // in case it's an abstract syntax tree
    inTranslationGuard guard(inTranslation, filename);
    em.sync();
    return ast->transAsFile(*this, id);
  }
  // otherwise, try loading as a dynamic library
  if (string const dllPath= tryGetDllPath(filename); !dllPath.empty()) {
    if (!getSetting<bool>("ffi")) {
      ffiNotSupportedError(dllPath);
      return nullptr;
    }

    // in this case, FFI is enabled and we can proceed
    inTranslationGuard guard(inTranslation, filename);
    em.sync();
    // specifically, filename here is used as key
    return loadDynLib(filename, dllPath, this);  // NOLINT(readability-suspicious-call-argument)
  }

  // otherwise, throw a parser error
  parser::parserError(filename);
  return nullptr;
}

record *genv::loadTemplatedModule(
      symbol id,
      string filename,
      mem::vector<absyntax::namedTy*> *args
) {

  // Same -noglobalread search-path gate as loadModule; see there.
  if(!settings::globalread() && !parser::isURL(filename) && !insearchpath(filename))
    readDisabled();

  // Get the abstract syntax tree.
  absyntax::file *ast = parser::parseFile(filename,"Loading");

  inTranslationGuard guard(inTranslation, filename);

  em.sync();

  return ast->transAsTemplatedFile(*this, id, args);
}


void genv::checkRecursion(string filename) {
  if (find(inTranslation.begin(), inTranslation.end(), filename) !=
      inTranslation.end()) {
    em.sync();
    em << "error: recursive loading of module '" << filename << "'\n";
    em.sync(true);
    throw handled_error();
  }
}

record *genv::getModule(symbol id, string filename) {
  checkRecursion(filename);

  symbol index=symbol::literalTrans(filename);
  record *r=imap[index];
  if (r)
    return r;

  r=loadModule(id, filename);
  // Don't add an erroneous module to the dictionary in interactive mode, as
  // the user may try to load it again.
  if (!interact::interactive || !em.errors()) {
    imap[index]=r;
  }

  return r;
}

record *genv::getTemplatedModule(
    string filename,
    mem::vector<absyntax::namedTy*>* args
) {
  checkRecursion(filename);

  types::signature* sig = new types::signature();
  stringstream buf;
  buf << filename << "/";
  for (auto arg : *args) {
    sig->add(formal(arg->t, arg->dest));
    buf << arg->dest << "/";
  }
  buf << sig->handle() << "/";
  symbol index=symbol::literalTrans(buf.str());

  record *r=imap[index];
  if (r)
    return r;
  else {
    r=loadTemplatedModule(index, filename, args);
    // Don't add an erroneous module to the dictionary in interactive mode, as
    // the user may try to load it again.
    if (!interact::interactive || !em.errors()) {
      imap[index]=r;
    }

    return r;
  }
}

record *genv::getLoadedModule(symbol id) {
  return imap[id];
}

typedef vm::stack::importInitMap importInitMap;

importInitMap *genv::getInitMap()
{
  struct initMap : public importInitMap, public gc {
    genv &ge;
    initMap(genv &ge)
      : ge(ge) {}
    lambda *operator[](string s) {
      record *r=ge.imap[symbol::literalTrans(s)];
      return r ? r->getInit() : 0;
    }
  };

  return new initMap(*this);
}
IAsyRecord*
genv::loadFileModule(const char* moduleName, const char* fileName)
{
  auto const moduleSym= symbol::literalTrans(moduleName);
  auto const fileSym=
          fileName == nullptr ? moduleSym : symbol::literalTrans(fileName);
  return getModule(moduleSym, fileSym);
}
IAsyRecord* genv::loadExistingModule(const char* id)
{
  return getLoadedModule(symbol::literalTrans(id));
}

} // namespace trans
