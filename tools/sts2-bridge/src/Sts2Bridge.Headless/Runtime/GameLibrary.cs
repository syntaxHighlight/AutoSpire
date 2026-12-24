using System.Reflection;

namespace Sts2Bridge.Headless.Runtime;

internal static class GameLibrary
{
    internal static void RegisterResolver()
    {
        var libDir = Environment.GetEnvironmentVariable("STS2_LIB_DIR");
        if (string.IsNullOrWhiteSpace(libDir))
        {
            var baseDir = AppContext.BaseDirectory;
            var candidate = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "..", "lib"));
            libDir = Directory.Exists(candidate) ? candidate : Path.Combine(baseDir, "lib");
        }

        AppDomain.CurrentDomain.AssemblyResolve += (_, args) =>
        {
            var name = new AssemblyName(args.Name).Name;
            if (string.IsNullOrEmpty(name)) return null;
            var path = Path.Combine(libDir, name + ".dll");
            return File.Exists(path) ? Assembly.LoadFrom(path) : null;
        };
    }
}
