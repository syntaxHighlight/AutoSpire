using System.Reflection;
using System.Runtime.Loader;

internal static class TrashHeapSeeds
{
    public static void Write(string original, string godot, string[] cards, string[] firstActs)
    {
        if (cards.Length != 10 || firstActs.Length != 2 || !firstActs.Contains("ACT.UNDERDOCKS"))
            throw new InvalidDataException("Unexpected Trash Heap or first-act denominator");

        var protocol = Console.Out;
        Console.SetOut(Console.Error);
        var libraryDirectory = Path.GetDirectoryName(Path.GetFullPath(original))!;
        AssemblyLoadContext.Default.Resolving += (context, name) =>
        {
            var file = name.Name == "GodotSharp" ? Path.GetFullPath(godot) : Path.Combine(libraryDirectory, name.Name + ".dll");
            return File.Exists(file) ? context.LoadFromAssemblyPath(file) : null;
        };
        var game = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(original));
        var nativeRng = game.GetType("MegaCrit.Sts2.Core.Random.Rng", throwOnError: true)!;
        var nativeRunRng = game.GetType("MegaCrit.Sts2.Core.Runs.RunRngSet", throwOnError: true)!;
        var rngConstructor = nativeRng.GetConstructor([typeof(ulong), typeof(string)])!;
        var runConstructor = nativeRunRng.GetConstructor([typeof(string)])!;
        var numericSeed = nativeRunRng.GetProperty("Seed")!;
        var nextItem = nativeRng.GetMethod("NextItem")!.MakeGenericMethod(typeof(string));

        string First(ulong seed, string stream, string[] items) => (string)nextItem.Invoke(
            rngConstructor.Invoke([seed, stream]), [items])!;

        var witnesses = new Dictionary<string, string>(StringComparer.Ordinal);
        for (int i = 0; i < 512 && witnesses.Count < cards.Length; i++)
        {
            string seed = $"TRASH{100000 + i}";
            var nativeSeed = (ulong)numericSeed.GetValue(runConstructor.Invoke([seed]))!;
            if (First(nativeSeed, "act_selection", firstActs) != "ACT.UNDERDOCKS") continue;
            // EventModel.BeginEvent seeds the private stream with the event ID and solo player slot 0.
            witnesses.TryAdd(First(nativeSeed, "TRASH_HEAP", cards), seed);
        }
        if (witnesses.Count != cards.Length)
            throw new InvalidDataException("The bounded native RNG sample did not cover the full Trash Heap array");

        protocol.WriteLine("index\tid\tseed");
        for (int i = 0; i < cards.Length; i++) protocol.WriteLine($"{i}\t{cards[i]}\t{witnesses[cards[i]]}");
    }
}
